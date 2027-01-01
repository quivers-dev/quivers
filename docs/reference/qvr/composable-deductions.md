# Composable deductions and rule schemata

To reuse a [deduction](../../guides/deduction.md#qvr-syntax)'s rules with another lexicon,
declare the atoms and rules in a deduction signature and type each lexicon module against
that signature. A deduction can extend signatures and take lexicon modules. A rule schema
declares one family of rules indexed by static parameters and a `rules` line chooses an instance.

[`compose_deductions`][quivers.dsl.deduction_composition.compose_deductions] combines the
parts into the deduction read by the reference machine, the compiled runtime, and the
transpilers. A failure to compose the parts produces a `qiec-deduction` diagnostic during
checking. [The semantics](../../semantics/composable-deductions.md) defines the composition.

| Form | Where | Meaning |
| --- | --- | --- |
| `deduction signature S` | statement | atoms, binders, rules, schemata, and lexical declarations; no lexicon, no `refines`, and no header |
| `constructor word : Int -> Item` | body line of a deduction or a signature | declare a constructor of the generated item family |
| `sorts` with lines `Mode : object` | body block of a deduction or a signature | declare [sorts of terms](#sorts-of-terms) beside `Item` |
| `atoms Star, Plain : Mode` | body line, also of a lexicon module | declare atoms of a sort |
| `extends S, T[n <= 1]` | body line of a deduction or a signature | include the signatures, restricting `T`'s schema instances |
| `lexicon L for S` | statement | lexical entries whose categories are atoms of `S` |
| `lexicon L, M` | body line of a deduction | take the entries of the lexicon modules |
| `extends S shared`, `lexicon L per instance` | an entry of either line | weigh the rules or entries taken ([weight modes](#weight-modes)) |
| `rule r[n : Nat, e : Dir] : ...` | body line | a rule schema over the parameters `n` and `e` |
| `rules r[n <= 2, e in Dir] where c` | body line | the instances of `r` the constraints admit |
| `Y \|e Z ... n` | rule pattern of a schema | `Y` taking `n` arguments through the slash `e` |
| `e(z ... n, B)` | rule pattern of a schema | `e` applied once per name `z_1` through `z_n`, nested to the right ([name sequences](#name-sequences)) |
| `#[shared = F(n)]` | a rule's pragma | the rule's weight is the learnable family `F` at `n` |
| `module D : Deduction extends S` | computation's module parameter, or `D : Deduction extends S` for a functor's | any deduction extending `S` that runs in a semiring instance |
| `module D : Deduction[W = I] extends S` | computation's module parameter, or `D : Deduction[W = I] extends S` for a functor's | any deduction extending `S` that runs in the instance `I` |

The words `extends`, `rules`, and `Deduction` are keywords only where these forms start, so each
can still name an atom, a rule, a computation, or a signature; `lexicon` starts a lexicon module
only at the start of a statement, and `deduction signature : A -> B` is still a deduction named
`signature`.

## Deduction signatures and lexicon modules

<!-- compile: cumulative -->
```qvr
object Term : FinSet 16

deduction signature CCGCore
    atoms NP, S, N, Fwd, Bwd, span
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)

deduction signature Composition
    extends CCGCore
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))
    rule bwd_comp : span(I, K, Bwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Bwd(X, Z))

lexicon Nominals for CCGCore
    atoms the, dog
    "the" : Fwd(NP, N) = the
    "dog" : N = dog

lexicon Verbals for CCGCore
    atoms barks
    "barks" : Bwd(S, NP) = barks

deduction CCG : Term -> Term [start=S, depth=6]
    extends CCGCore, Composition
    lexicon Nominals, Verbals
```

`CCG` is the deduction whose atoms are those of its signatures, then of its lexicon modules, then
its own; whose rules are those of its signatures, then its own; and whose lexicon is the entries
of its lexicon modules in the order they are named, then its own inline entries. It keeps its own
header: its options, its [semiring](semirings.md), and its `deriving` clause. A signature's body takes `sorts`, `atoms`,
`constructor`, `binders`, `rule`, `rules`, and `extends` lines, and the lexical declarations of
[Lexicons](lexical-entries.md): `categories`, `semantics`, `template`, `lexical rule`, and atoms with
features. A deduction takes each of them from the signatures it extends, as it takes their rules. Put
lexical entries in a lexicon module or a deduction. A signature has no `refines` line, since a
refinement takes every entry of its base. A lexicon module's `atoms` line declares the logical-form
constants it introduces.

Parts are identified by where they are declared, never by spelling:

- a signature reached along two paths (`CCG` extends `CCGCore` directly and through
  `Composition`) contributes its atoms and rules once;
- two declarations introducing one atom name (two lexicon modules, a lexicon module and a
  signature, or a deduction and a signature it extends) are refused, naming both;
- two rules of one name from different declarations are refused, and so are two lexical rules,
  two category sets, or two templates of one name, or two `semantics` blocks;
- a rule can apply the atoms and item constructors declared in its own signature or in a signature it extends;
- a rule's identifiers are resolved where the rule is written, so an atom a deduction or a
  signature declares downstream never captures a variable of a rule it inherits: a grammar may
  name a category `A` or `X` while extending rules whose variables are spelled `A` and `X`; the same
  holds for the variables of an inherited lexical rule and of an inherited `semantics` clause;
- every atom of an entry's category in `lexicon L for S` is an atom of `S` or of a signature `S`
  extends, and a deduction taking `L` extends `S`.

`extends` takes signatures only: a deduction cannot be extended, since its lexicon and header are
not a core. Signatures that extend one another in a cycle are refused with the cycle.

## Constructors for input facts

Declare a constructor explicitly when a caller passes an item whose shape the
rules leave unspecified. For instance, a caller can put a silent position in a
fact that the rules carry through the chart.

```qvr
deduction signature Positions
    atoms at, answer
    constructor silent : Int, Int -> Item
    rule finish : at(0, P) |- answer(P)
```

In a deduction `G` extending `Positions`, `G.silent(2, 1)` has type `G.Item`.
The fields in a declaration can be `Nat`, `Int`, `Item`, `String`, or a data type
([Data in item slots](#data-in-item-slots)). An explicit constructor
has a fixed arity and field types. A signature reached through several
extensions contributes the declaration once. If two parts declare the same
constructor name, the diagnostic names both origins.

Two of these types hold numbers. An `Int` slot holds an integer, negative
integers included, and compares it by equality, as a `String` slot does a
string. A `Nat` slot holds a natural number that a rule may count with: a
chart position, or a number of variables. An offset `N + 1` and the bound of
a scoped variable ([Terms with bound variables](#terms-with-bound-variables)) are
written in `Nat` slots only, and a slot that shares a variable with `span`'s
positions in a deduction with a lexicon is a `Nat` slot. A rule never matches
one kind with the other.

```qvr
deduction signature Measured
    constructor at : Nat, Int -> Item
    constructor height : Int -> Item
    rule climb : at(N, H) |- at(N + 1, H)
    rule read : at(N, H) |- height(H)
```

| Written | Diagnostic |
| --- | --- |
| `climb` with `at : Int, Int -> Item` | ``deduction 'G': `N + 1` is written in slot 1 of 'at', which holds an integer; an offset matches a natural number, which an item constructor's slot written `Nat` holds`` |
| `read : at(N, H) \|- height(N)` | ``deduction 'G': variable 'N' holds both a position or an item and an integer; an item constructor's slot written `Nat` holds a position and one written `Int` an integer, and a rule matches neither with the other`` |

An item can retain positions inside another item. For instance, the two
occurrences of `K` in `join` require the left edge of one stored
interval to coincide with the right edge of the next.

```qvr
deduction signature Intervals
    atoms span, state, leaf, nil, joined
    constructor hold : Nat, Nat, Item -> Item
    rule seed : span(I, J, leaf) |- state(hold(I, J, nil))
    rule push : state(X), span(K, J, leaf) |- state(hold(K, J, X))
    rule join : state(hold(K, J, hold(I, K, X))) |- joined(I, J, X)
```

Each `hold` stores two positions and an item. Nesting leaves the positions
available to guards. The depth of the item grows by one per `hold`.
If a field inside a term holds both literal coordinates and variables,
declare the field as `Nat`. In an undeclared term a numeral such as the
degree in `Comp(2, F, G)` denotes schema data.

## Data in item slots

A slot of an item constructor can hold a value of a data type, so a calculus
can state its rules over the formulas of the logic it is about. The slot's
type is `String`, a declared family, or an object sort of a term
[syntax](object-languages.md).

```qvr
import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Conj : Formula, Formula -> Formula

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    constructor hyp : Formula -> Item
    rule split : need(Conj(A, B)) |- need(A)
    rule split_right : need(Conj(A, B)) |- need(B)
    rule join : need(Conj(A, B)), done(A), done(B) |- done(Conj(A, B))
    rule assume : need(A), hyp(A) |- done(A)
```

A rule pattern writes a data value as a program writes it: a constructor
application, a nullary constructor, or a string literal, with pattern
variables for its parts. An atom's slots need no declaration: a slot holds
a string where a pattern puts a string literal, and data where a pattern
applies a constructor of a type that a declared slot holds, the type
inferred from the constructor. A variable that occurs in two slots must
hold one type in both.

A family qualifies when it is first-order data of one type: it has no index
binders, none of its constructors binds static variables or refines the
result type, and its fields are themselves `Int`, `String`, or such data.
Type parameters are allowed and are fixed by the slot's type. An object sort
`Sig.S` of a term syntax qualifies; its value is the family elaboration
declares for the sort, with one constructor per syntax constructor into `S`
and the variable constructor `Sig.S.var`. A sort with a binding constructor
qualifies, and its terms are written with scopes
([Terms with bound variables](#terms-with-bound-variables)).

When an equation of the syntax acts on a sort that a slot's terms contain,
terms built differently may be equal, so the item constructor states how its
slots tell them apart, in an option block after the arity:

<!-- compile: false, because its lines belong to a deduction's body, shown outside the deduction that would hold them -->
```qvr
constructor check : Lambda.Term -> Item [terms=built]
constructor seen : Lambda.Term -> Item [terms=normalized]
```

| Reading | Items are one when | Use |
| --- | --- | --- |
| `terms=built` | their terms are built alike, in the free term algebra | a deduction that inspects how a term is built, such as a checker of annotated terms, which matches a redex as written |
| `terms=normalized` | their terms have one normal form | a deduction that reasons modulo the equations; each term entering the slot, from a fact, a query or a rule's conclusion, is replaced by its normal form under the syntax's generated normalizer |

`normalized` needs every equation of the syntax oriented (`~>`); the syntax's
check already requires its rules to terminate, by proof or by `assume
terminating`, and to be confluent, so a normal form is unique. The option
applies to every slot of its constructor whose sort an equation reaches.

A rule's pattern matches the stored normal form, so a premise that writes a
redex matches no item of a normalized slot. The chart queries, the queries
over facts and the certificate queries run a deduction with normalized
slots. The agenda engine, `parse_linear`, and the queries that list
derivations or outcomes refuse it.

A rule, a view's template, and the image of an equation a view sends all
read a constructor in the module that writes them. A constructor that module
declares is written by its name, `Conj`, or through its type,
`Formula.Conj` (`Logic.Proof.Assumed` for a syntax), and keeps that reading
when another module imports the deduction or the view. A constructor
imported from another module is written through the import or through its
imported type, as in a program: with `import logic as P`, the rule
`need(P.Conj(A, B)) |- need(A)` refers to the constructor `Conj` of the module
`logic`, as do `P.Formula.Conj`, `Formula.Conj` under `open P (Formula)`,
and `Conj` under `open P (Conj)` or `open P`. An unknown member is refused as
in any other position.

A bare label is read in this order: a variable of the view's operation; a
symbol of the deduction's vocabulary, its atoms, binders and item
constructors, including those of a signature another module declares; a
constructor the writing module declares; a constructor one `open` of the
writing module brings into scope; and, in a rule, a pattern variable. A rule
thus cannot spell a variable like a constructor in scope: such a variable must
be renamed, whatever slot it fills. A name a scope of the pattern binds, and a
variable the rule's brackets declare, come before all of these. A bare
label that two opens bring in as different constructors is refused where it
is written (`name-ambiguous`), with both constructors named, as any bare
name two opens bring into scope is.

| Label in a pattern | Reads as |
| --- | --- |
| a variable of the operation, in a view's template | the variable |
| an atom, binder or item constructor of the deduction | that symbol, before any constructor of the same name |
| `Conj`, `Formula.Conj`, declared by the writing module | that constructor |
| `P.Conj`, `P.Formula.Conj`, `Formula.Conj` with `Formula` opened | the imported constructor |
| `Conj` with `Conj` opened from one import | the imported constructor |
| `Conj` opened from two imports that declare different constructors | refused (`name-ambiguous`) |
| a constructor the writing module declares or opens, in a slot of another type | refused: the slot has no part in what a name denotes |
| a constructor with arguments, written without them | refused |
| any other name, in a rule | a pattern variable |

Two items are one exactly when they are built alike: the same constructors,
the same numbers, and equal strings, after each term in a `terms=normalized`
slot is replaced by its normal form. The chart, the closure, the weighted
goals, finite certificates, and the agenda engine all key items this way.
`G.show` renders an item with each data constructor labelled by its family,
as `hyp(Formula::Conj(Formula::Atom("p"),Formula::Atom("q")))`, and each
string quoted, with every quotation mark and backslash inside it escaped,
so two items render alike exactly when they are one.

| Refused slot type | Diagnostic |
| --- | --- |
| `Real` | `... has type Real, which a deduction's item cannot hold: its equality is not reflexive (NaN differs from itself), so it cannot decide which items are one; a real payload belongs in the item's weight` |
| `Bool` | `... has type Bool, which a deduction's item cannot hold: it is a primitive value, not a constructor; declare a family with two constructors for the same data` |
| a sort whose terms contain terms of a sort an equation of the syntax acts on, with no `terms` option | ``... which a slot cannot hold as it stands: its terms contain terms of Propositional.Formula, on which an equation of syntax 'Propositional' acts, so terms built differently may be equal. State how the slot tells its terms apart after the arity: `[terms=built]` tells them apart by how they are built; `[terms=normalized]` tells them apart by their normal forms under the syntax's oriented equations`` |
| `terms=normalized` over an equation written with `=` | ``item constructor 'hyp' states `terms=normalized`, and syntax 'Propositional' states the equation(s) 'swap' with `=`, which give a term no normal form; ...`` |
| `terms=normalized` in a deduction whose rule concludes a variable no premise binds | ``item constructor 'hyp' states `terms=normalized`, and rule 'intro' concludes a term its premises do not bind, whose instances the search finds by unification; ...`` |
| a `terms` option on a constructor no equation reaches | ``item constructor 'typed' states `terms=built`, and no slot of it holds terms of a sort an equation of its syntax reaches, ...`` |
| a constructor in a slot of another type | `'Plain' is a constructor of Mode, written where a value of Formula is expected; a name in scope as a constructor is that constructor, never a variable, so rename the variable if one is meant` |
| a constructor written without its arguments | `'Conj' takes 2 arguments and is written with none; ...` |
| a string in a slot of another type | `the string "true" is written where a value of Formula is expected` |
| a variable in slots of two types | `variable 'N' holds both a string and a value of Formula` |

### Slots of an abstract type

A deduction in the body of a [functor](modules.md) can hold values of a type its module
parameter leaves abstract, which has no constructors there for a pattern to write. The
parameter's signature may then state a *view*: a pure operation of one value of the
abstract type whose result is a declared family. A rule pattern that applies a
constructor of that family, where a value of the abstract type is expected, matches the
values whose image under the view it matches.

```qvr
import std.semiring

object Domain : FinSet 1

family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Shape[Fm : Type] : Type deriving (Eq, Show)
    constructor Atomic : Shape[Fm]
    constructor Residual : Direction, Fm, Fm -> Shape[Fm]

signature Formulas
    family Formula : Type
    define view(a : Formula) : Shape[Formula] !{}

module Calculus(F : Formulas)
    export deduction D[W = std.semiring.Boolean] : Domain -> Domain
        constructor have : F.Formula -> Item
        constructor got : F.Formula -> Item
        rule over_elim : have(Residual(Rightward, A, B)), have(B) |- got(A)
        rule under_elim : have(B), have(Residual(Leftward, A, B)) |- got(A)

module Slashes
    export family Formula : Type deriving (Eq, Show)
        constructor Atom : String -> Formula
        constructor Over : Formula, Formula -> Formula
        constructor Under : Formula, Formula -> Formula
    export define view(a : Formula) : Shape[Formula] !{} =
        case a
            Atom(s) =>
                return Atomic
            Over(x, y) =>
                return Residual(Rightward, x, y)
            Under(x, y) =>
                return Residual(Leftward, x, y)

module Written = Calculus(Slashes)

define derives(f : Slashes.Formula, g : Slashes.Formula, a : Slashes.Formula) : Bool !{} =
    let facts = Written.D.weighted_cons(Written.D.have(f), true, Written.D.weighted_cons(Written.D.have(g), true, Written.D.weighted_nil))
    let r <- Written.D.Certificate.search(facts, Written.D.got(a), 10, 1000, Written.D.SearchOrder.Earliest)
    case r
        Written.D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "both slashes are residuals" =
    let p = Slashes.Atom("p")
    let q = Slashes.Atom("q")
    expect derives(Slashes.Over(p, q), q, p)
    expect derives(Slashes.Under(p, q), q, p)
    expect not derives(Slashes.Over(p, q), p, q)
```

Every operation the parameter's signature states with that type is a view, and nothing
else marks it as one: one argument, of a type the signature leaves abstract; no static
parameters; the empty effect row; and an application of a family the signature does not
leave abstract as its result. A view must be total, by the
[check a rule guard passes](#inline-rule-guards), and may be recursive.

`have(Residual(Rightward, A, B))` reads as follows. The premise matches any item
`have(F)`; the rule applies when `view(F)` is `Residual(Rightward, A, B)`, and this match
binds `A` and `B`. The variable `F` has no name in the rule, so a `when` condition reads
`A` and `B` alone, and a learned weight is keyed by them. A pattern may occur inside
another, `have(Residual(Leftward, Residual(Rightward, A, B), C))`, where the inner one
matches the value the outer one binds. A pattern written twice in a rule stands for one
value, so `have(Atomic), have(Atomic) |- got(Atomic)` takes one formula twice and
concludes it.

A view is applied to a value and never inverted, since it need not be injective: several
formulas may have one image. The conclusion may thus write such a pattern only where a
premise writes the same one.

| Refused | Diagnostic |
| --- | --- |
| a constructor of no view's codomain | `'Tensor' is written where a F.Formula is expected; F.Formula is abstract here, so a pattern reads it through a view of its signature (...), and no codomain has a constructor 'Tensor'` |
| a constructor of the codomains of two views | `... it is a constructor of the codomain of several views of the signature (...), so the pattern does not say which one reads the value` |
| a pattern in the conclusion that no premise writes | ``rule 'r' reads Residual(Rightward, A, B) through view `view` where no premise holds the value; a view is applied to a value a premise matched and is never inverted, so a premise must hold the value it reads`` |

A rule keeps the views of the module that writes it. A deduction outside the functor that
extends a deduction signature of an instance takes its rules with their views, and its
own rules write the formula type's own constructors.

### Terms with bound variables

A slot whose sort has a binding constructor holds terms with
[de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index), so two
items are one exactly when their terms are equal up to the names of bound
variables. A rule writes a binding argument as a scope `x. body`, with one
name per variable the constructor binds, and names those variables in the
body:

| Form | Meaning |
| --- | --- |
| `All(x. Pred("p", x, x))` | a binder whose body uses its variable |
| `All(x. M[x])` | in a premise, matches any body and binds `M` to it, with `x` its parameter |
| `M[Sig.S.var(N)]` | in a premise, matches a term and binds `M` to it with every free occurrence of the variable `N` made its parameter |
| `M[t]` | the body `M` holds, its parameter replaced by `t` without capture |
| `All(x. B)` | a body that does not mention `x`: a premise matches only such bodies, and a conclusion moves `B` under the binder |
| `Sig.S.var(N)` | the free variable with index `N`; in a premise, it matches a free variable and binds `N` to its index |

In a premise, an instantiation of a rule variable at distinct variable
terms is an *abstraction*: `M[x]` at a variable a scope around it binds, as
in `All(x. M[x])`, or `M[Sig.S.var(N)]` at a variable free in the item,
whose index `N` an earlier premise or position fixes. It matches a term
when `M` is that term with every free occurrence of the named variables
made its parameters, so it means that `M` has no free occurrence of them.
This is the eigenvariable condition of the generalization rule
([Gentzen 1935](https://doi.org/10.1007/BF01201353)), and at variables the
scopes bind it is a higher-order pattern in the sense of
[Miller (1991)](https://doi.org/10.1093/logcom/1.4.497): either way the
solution is unique, found by abstracting the variables. The first
occurrence binds `M`; at a later one, or when an earlier premise bound `M`,
the term must abstract to the same body. Any other premise instantiation,
such as `hyp(M[T])`, is computed once the premises before it fix `M` and
`T`, and compared; a conclusion's instantiations are built by
substitution. In the bracket `M[t]`, the brackets instantiate exactly when
the position holds a term of a syntax; at any other position they select
features.

The condition is the meaning of the form, not a choice among solutions.
Matched against `q(var 0, var 0)`, the premise `M[Logic.Term.var(0)]` binds
`M` to `q(x, x)`, and never to `q(x, var 0)` or `q(var 0, x)`, though each
of them instantiates to the term. A calculus whose body may mention the
variable outside the abstraction states that with a variable the premises
bind, `M[T]`, which is computed and compared rather than abstracted.

Natural-deduction checking of universal introduction checks its body at a
world with one more eigenvariable, and generalizes exactly that variable:

```qvr
import std.semiring

object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
        Proof : object
        Name : data
    constructors
        Con : Name -> Term
        Rel : Name, Term, Term -> Formula
        All : (x : Term).Formula -> Formula
        Ax : Formula -> Proof
        Gen : Proof -> Proof

deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    constructor infer : Nat, Logic.Proof -> Item
    constructor has : Nat, Logic.Proof, Logic.Formula -> Item
    rule axiom : infer(N, Ax(A)) |- has(N, Ax(A), A)
    rule gen_open : infer(N, Gen(P)) |- infer(N + 1, P)
    rule gen : infer(N, Gen(P)), has(N + 1, P, M[Logic.Term.var(N)]) |- has(N, Gen(P), All(x. M[x]))

define verdict(p : Logic.Proof, a : Logic.Formula) : String !{} =
    let facts = Checks.weighted_cons(Checks.infer(0, p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(0, p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(_) =>
            return "proved"
        Checks.WitnessResult.Refuted =>
            return "refuted"
        _ =>
            return "incomplete"

test "generalization abstracts every occurrence of the eigenvariable" =
    let x = Logic.Term.var(0)
    let p = Gen(Ax(Rel("q", x, x)))
    expect verdict(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(0)))) == "proved"
    expect verdict(p, All(Rel("q", Logic.Term.var(0), Logic.Term.var(1)))) == "refuted"
```

At world `1` the axiom proves `q(var 0, var 0)`, and `gen` concludes
`∀x.q(x, x)`. Under the binder, `Logic.Term.var(1)` is the free variable
`var 0`, so the second goal is `∀x.q(x, var 0)`: it instantiates to the same
formula, but its body mentions the eigenvariable, and it is refuted. The
closure, certificate search and check, and the agenda engine agree. Certificate search over schematic items abstracts a term only when
none of its metavariables may stand for a named variable, that is, when
each is scoped below it; otherwise it lowers their scopes to keep the
instances that avoid the variable, and a closure that then finishes
without the goal does not refute it. The answer is then `Incomplete` unless a
[finite model](#refutation-by-a-finite-model) refutes the goal.

| Refused | Diagnostic |
| --- | --- |
| a first occurrence at a term not written as a variable | `premise 0 of 'r' instantiates M[Logic.Term::Con(c)] at Logic.Term::Con(c), which is not written as a variable term, so the matched term is an instance of many bodies or of none; ...` |
| a variable whose index nothing fixes | `premise 0 of 'r' instantiates M[Logic.Term::Logic.Term.var(K)] at a variable whose index K no earlier premise or position fixes, so the variable it abstracts is undetermined; ...` |
| one variable twice | `premise 1 of 'r' instantiates M[...] at one variable twice, so the matched term is an instance of many bodies or of none; ...` |
| a variable of a sort no constructor binds | ``'FO.Derivation.var' is written where a FO.Derivation is expected, and FO.Derivation has no variables: a sort of a syntax has the variable constructor `FO.Derivation.var` when a constructor of the syntax binds a FO.Derivation, and none does`` |

### Scoped rule variables and world numbers

A rule binder `T : Sig.S[N]` declares a variable of the rule that ranges over
the terms of `Sig.S` whose free variables all lie below the number `N`. A
premise fixes `N`; a premise may also fix `T`, and if none does, `T` is
schematic and certificate search picks it by unification. A number variable
plus a numeral, `N + 1`, is written where a `Nat` slot is: a premise matches
a number of at least `1` and binds `N` to the number less one, and a
conclusion holds `N`'s number plus one.

Together they state the eigenvariable condition of a first-order sequent
calculus. An item carries the number `N` of eigenvariables introduced so
far, which are the free variables `0, ..., N - 1`. A rule that introduces an
eigenvariable uses `Sig.S.var(N)` and moves to `N + 1`. A rule that picks a
term is the one that is scoped: the term may mention only eigenvariables
already introduced.

```qvr
import std.semiring

object Domain : FinSet 1

syntax Logic
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Fun : Name -> Term
        Pred : Name, Term, Term -> Formula
        All : (x : Term).Formula -> Formula
        Exists : (x : Term).Formula -> Formula

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor need : Nat, Logic.Formula, Logic.Formula -> Item
    constructor done : Nat, Logic.Formula, Logic.Formula -> Item
    constructor pick : Nat, Logic.Formula, Logic.Term, Logic.Formula -> Item
    rule identity : need(N, A, A) |- done(N, A, A)
    rule all_right : need(N, B, All(x. M[x])) |- need(N + 1, B, M[Logic.Term.var(N)])
    rule all_right_done : need(N, B, All(x. M[x])), done(N + 1, B, M[Logic.Term.var(N)]) |- done(N, B, All(x. M[x]))
    rule exists_left : need(N, Exists(x. M[x]), C) |- need(N + 1, M[Logic.Term.var(N)], C)
    rule exists_left_done : need(N, Exists(x. M[x]), C), done(N + 1, M[Logic.Term.var(N)], C) |- done(N, Exists(x. M[x]), C)
    rule all_left[T : Logic.Term[N]] : need(N, All(x. M[x]), C) |- pick(N, All(x. M[x]), T, C)
    rule all_left_need : pick(N, All(x. M[x]), T, C) |- need(N, M[T], C)
    rule all_left_done : pick(N, All(x. M[x]), T, C), done(N, M[T], C) |- done(N, All(x. M[x]), C)
    rule exists_right[T : Logic.Term[N]] : need(N, B, Exists(x. M[x])) |- pick(N, Exists(x. M[x]), T, B)
    rule exists_right_need : pick(N, Exists(x. M[x]), T, B) |- need(N, B, M[T])
    rule exists_right_done : pick(N, Exists(x. M[x]), T, B), done(N, B, M[T]) |- done(N, B, Exists(x. M[x]))

define verdict(a : Logic.Formula, c : Logic.Formula) : String !{} =
    let facts = G.weighted_cons(G.need(0, a, c), true, G.weighted_nil)
    let r <- G.Certificate.search(facts, G.done(0, a, c), 2000, 200000, G.SearchOrder.Earliest)
    case r
        G.WitnessResult.Proved(_) =>
            return "proved"
        G.WitnessResult.Refuted =>
            return "refuted"
        _ =>
            return "incomplete"

test "quantifier exchange holds in one direction" =
    let ea = Exists(All(Pred("p", Logic.Term.var(0), Logic.Term.var(1))))
    let ae = All(Exists(Pred("p", Logic.Term.var(1), Logic.Term.var(0))))
    expect verdict(ea, ae) == "proved"
    expect verdict(ae, ea) == "refuted"
```

The left rule of `All` and the right rule of `Exists` carry the scope. The
right rule of `All` and the left rule of `Exists` pick nothing: their
eigenvariable is `var(N)`, fresh because every term at world `N` is scoped
below `N`. Scoping those rules instead is refused, since the scoped name is
then no variable of the rule. In the test, `∃y∀x.p(x, y) ⊢ ∀x∃y.p(x, y)`
is proved, while its converse is refuted: proving it would need the
existential's witness to be the eigenvariable the universal introduces
later, and the scope rules that out. Without the two scopes the search
proves the converse.

A scoped sort need not have variables of its own: `Logic.Formula[N]` bounds
the free variables of a formula, which are the variables of `Logic.Term` its
terms hold. A scoped sort takes one bound for each sort whose variables its
terms can hold, in the order the `sorts` block declares those sorts; a sort
none of whose terms can hold a variable is refused. A variable the rule writes as the body of a scope, `x. M[x]` or
`M[T]`, is scoped as the abstraction: `[M : Logic.Formula[N]]` holds when
the free variables of `x. M[x]` lie below `N`, so those of the body lie
below `N + 1`, with `x` counted. Every occurrence of a scoped variable
takes the same number of values, and a rule that writes one both as a term
and as a body is refused. The eigenvariable condition of existential
elimination in natural deduction is a scope on a formula, and the rule
that packs a witness scopes the abstraction it packs:

```qvr
import std.semiring

object Domain : FinSet 1

syntax FO
    sorts
        Term : object
        Formula : object
        Derivation : object
        Name : data
    constructors
        Con : Name -> Term
        Pred : Name, Term -> Formula
        Exists : (x : Term).Formula -> Formula
        Assumed : Formula -> Derivation
        Pack : (x : Term).Formula, Term, Derivation -> Derivation

deduction ND[W = std.semiring.Boolean] : Domain -> Domain
    constructor infer : Nat, FO.Derivation -> Item
    constructor has : Nat, FO.Derivation, FO.Formula -> Item
    rule assumption : infer(N, Assumed(A)) |- has(N, Assumed(A), A)
    rule pack_open : infer(N, Pack(x. M[x], T, P)) |- infer(N, P)
    rule pack[M : FO.Formula[N]] : infer(N, Pack(x. M[x], T, P)), has(N, P, M[T]) |- has(N, Pack(x. M[x], T, P), Exists(x. M[x]))

define infers(n : Int, p : FO.Derivation, a : FO.Formula) : Bool !{} =
    let facts = ND.weighted_cons(ND.infer(n, p), true, ND.weighted_nil)
    let r <- ND.Certificate.search(facts, ND.has(n, p, a), 1000, 100000, ND.SearchOrder.Earliest)
    case r
        ND.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a packed abstraction is in scope" =
    let c = Con("c")
    let outer = Pred("q", FO.Term.var(1))
    expect infers(0, Pack(Pred("p", FO.Term.var(0)), c, Assumed(Pred("p", c))), Exists(Pred("p", FO.Term.var(0))))
    expect not infers(0, Pack(outer, c, Assumed(Pred("q", FO.Term.var(0)))), Exists(outer))
    expect infers(1, Pack(outer, c, Assumed(Pred("q", FO.Term.var(0)))), Exists(outer))
```

A derivation that binds terms and hypotheses holds variables of both, which are
numbered apart ([Variables of several sorts](object-languages.md#variables-of-several-sorts)),
so its scope is a pair of bounds. Here `N` counts the terms introduced so far
and `H` the hypotheses:

```qvr
import std.semiring

object Domain : FinSet 1

syntax NK
    sorts
        Term : object
        Proof : object
        Hyp : index
        Name : data
    constructors
        Con : Name -> Term
        Use : Hyp, Term -> Proof
        Gen : (x : Term).Proof -> Proof
        Imp : (h : Hyp).Proof -> Proof
        Both : Proof, Proof -> Proof

deduction Scopes[W = std.semiring.Boolean] : Domain -> Domain
    constructor world : Nat, Nat, NK.Proof -> Item
    constructor candidate : NK.Proof -> Item
    constructor closed : Nat, Nat, NK.Proof -> Item
    rule in_scope[P : NK.Proof[N, H]] : world(N, H, Q), candidate(P) |- closed(N, H, P)

define scoped(n : Int, h : Int, p : NK.Proof) : Bool !{} =
    let facts = Scopes.weighted_cons(Scopes.world(n, h, p), true, Scopes.weighted_cons(Scopes.candidate(p), true, Scopes.weighted_nil))
    let r <- Scopes.Certificate.search(facts, Scopes.closed(n, h, p), 100, 10000, Scopes.SearchOrder.Earliest)
    case r
        Scopes.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "each bound counts the variables of its own sort" =
    let open = Use(1, NK.Term.var(0))
    expect scoped(1, 2, open)
    expect not scoped(2, 1, open)
    expect scoped(0, 2, Gen(open))
    expect scoped(1, 1, Imp(open))
```

In the body `q(var(1))` of the first example, index `0` is the packed variable and index `1` is
the free variable `0` outside it, so the abstraction is in scope at world
`1` and not at world `0`.

The chart, the closure, certificate search and check, and the agenda engine
all check a scope; the span and elimination planners and the Boolean chart
for foreign queries refuse a scoped rule. Search carries the scope on the
metavariable it makes for a schematic `T`: binding it to a term checks the
bound and lowers the scope of every metavariable inside the term, as
[Nadathur (1993)](https://doi.org/10.1007/BF00881902) does for the levels of
logic variables.

| Refused | Diagnostic |
| --- | --- |
| a bound the rule does not use | `` rule 'r' declares `T : Logic.Term[K]`, and 'K' is no variable of its premises or its conclusion `` |
| a scoped variable the rule does not use | `` rule 'r' declares `T : Logic.Term[N]`, and 'T' is no variable of its premises or its conclusion `` |
| a bound that is not a number | `` rule 'r' declares `T : Logic.Term[A]`, and its patterns write 'A' where a value of Logic.Formula is expected; the bound is a natural number, which an item constructor's slot written `Nat` holds `` |
| too few or too many bounds | `` rule 'r' declares `P : NK.Proof[N]`, with 1 bound, and a term of 'NK.Proof' can hold variables of 2 sorts; write one bound for each, in this order: NK.Term, NK.Hyp `` |
| a sort without variables | `` rule 'r' declares `T : Logic.Formula[N]`, and 'Logic.Formula' is no sort of a syntax whose terms have variables; ... `` |
| a bound no premise binds | `'r' scopes 'T' below 'K', which no premise binds; the bound is the number of parameters an item has introduced, ...` |
| a bound a schematic rule may leave open | `the scope of 'T' in 'r' is bounded by 'K', which a premise may bind to a term a schematic rule left open; ...` |
| a scoped sort outside a rule | `the sort Logic.Term[k] bounds the free variables of a term, which only a binder of a deduction rule does` |
| a number in a term slot | `` `A + 1` is a number, written where a value of Logic.Formula is expected `` |

## Sorts of terms

The terms of a deduction have one sort, `Item`, unless it declares others. Declare a sort when a part
of an item is no item itself, as the mode of a slash in a modal categorial grammar is no category:

<!-- compile: qiec -->
```qvr
import std.semiring

object Word : FinSet 4

deduction signature Moded
    sorts
        Mode : object
    atoms S, NP
    atoms Star, Plain : Mode
    constructor span : Nat, Nat, Item -> Item
    constructor Fwd : Mode, Item, Item -> Item
    rule apply : span(I, K, Fwd(M, X, Y)), span(K, J, Y) |- span(I, J, X)
    rule compose : span(I, K, Fwd(Star, X, Y)), span(K, J, Fwd(Star, Y, Z)) |- span(I, J, Fwd(Star, X, Z))

deduction Modal[W = std.semiring.LogProb] : Word -> Word [start=S, depth=4]
    extends Moded
    lexicon
        "sees" : Fwd(Plain, S, NP) = S
        "Kim" : NP = S
```

`Modal.Item` is the family of the deduction's items and `Modal.Mode` that of its modes, with the
constructors `Modal.Star` and `Modal.Plain`. A line of the `sorts` block has the kind `object`. An
`atoms` line declares atoms of the sort after its colon, and of `Item` without one. The slots and the
result of a `constructor` can name a sort, thus `constructor Until : Item -> Mode` builds a mode from
an item. A sort is read before a type of the same name.

A name is read at the sort its slot declares, and refused at another. `Star` is the mode wherever a
pattern writes it, never a variable, so `Fwd(S, X, Y)` and `span(I, J, Star)` are refused where they
are written, in a rule and in a lexical category alike. A variable has the sort of the slots it
fills, and a rule that puts one variable in slots of two sorts is refused.

A deduction takes the sorts of the signatures it extends. Two declarations of one sort, like two of
one atom, are refused with both places: declare it in a signature both extend. A position is held by
an item, so a constructor of a declared sort writes `Int` for a number.

## Weighted chart goals

A deduction with a chart exposes `G.goals` and `G.closure`. `G.goals` lists
the derived start items with their weights, and `G.closure` lists every
derived item once, each with the semiring sum of its derivations. A lexical
deduction takes the tokens first, as `String[Fin n]`, and then the facts as
`G.WeightedItems`; a deduction without a lexicon takes the facts alone, so
`G.goals(facts)` and `G.closure(facts)` settle its rules over the facts.

A lexical deduction whose derivations a search bounds is run by the search, which derives only
what a start item rests on. A program that names `G.goals` or `G.closure` has the whole deduction run
by the chart, `G.run` and `parse` included, and their values are those of the search. A chart holds
every derived item, so a deduction with infinitely many is refused where such a query is named: a
unary rule such as `span(I, J, X) |- span(I, J, F(X))` needs the deduction's `depth`.

Both list items in one order. An item comes by the height of its shortest
derivation, with the axioms, the facts and the conclusions of premise-free
rules first. Items of one height follow their structure: constructors in the
order the deduction declares them, atoms before declared item constructors, and
two items of one constructor by their fields from left to right, a number by
its value, a string by its code points, a value of a declared family by its
constructors in the order of their declaration, and an item by this same order.
The order of the facts and of the rules does not matter.

```qvr
import std.semiring

object Token : FinSet 2

deduction G[Weight = std.semiring.Boolean] : Token -> Token [start=accepted]
    atoms span, S, permit, accepted, word
    rule finish : span(I, J, S), permit(I) |- accepted(I, J)
    lexicon
        "word" : S = word

define goals(tokens : String[Fin 1]) : G.WeightedItems !{} =
    let facts = G.weighted_cons(G.permit(0), true, G.weighted_nil)
    G.goals(tokens, facts)
```

A deduction without a lexicon reads its facts alone:

```qvr
import std.semiring

object Domain : FinSet 1

deduction R[W = std.semiring.Tropical] : Domain -> Domain [start=done]
    atoms at, done, a, b, c
    rule step_ab : at(a) |- at(b)
    rule step_bc : at(b) |- at(c)
    rule finish : at(c) |- done

define reached() : R.WeightedItems !{} =
    let facts = R.weighted_cons(R.at(R.a), 5.0, R.weighted_nil)
    R.closure(facts)
```

A program reads a list of results with its fold,
`G.WeightedItems.fold[R](algebra0, algebra1, xs)`, the fold
[`deriving (Fold)`](meta-and-deriving.md#deriving) gives a declared list: `algebra0 : Unit -> R`
answers the empty list, and `algebra1 : G.Item * G.W * R -> R` a cell from its item, its weight
and the fold of its tail. Generic code over a
[deduction bound](#what-every-deduction-provides) folds the same way:

```qvr
import std.semiring

object Domain : FinSet 1

deduction R[W = std.semiring.Tropical] : Domain -> Domain [start=done]
    atoms at, done, a, b, c
    rule step_ab : at(a) |- at(b)
    rule step_bc : at(b) |- at(c)
    rule finish : at(c) |- done

define reached_count() : Int !{} =
    let facts = R.weighted_cons(R.at(R.a), 5.0, R.weighted_nil)
    let items <- R.closure(facts)
    R.WeightedItems.fold[Int](u -> 0, cell -> cell[2] + 1, items)
```

The list uses the same constructors for facts and results. In each
`G.weighted_cons(item, weight, tail)`, the item belongs to `G.Item` and the
weight has the deduction's semiring carrier type. Use `G.weighted_nil` to run
with only lexical axioms, or, without a lexicon, with no axioms. Learned
weights in rules or lexical entries add the deduction's `Param` instance to
the query's effect row.

## Finite Boolean witnesses

A checked Boolean deduction `D` over ordinary unit rules can prove a ground
`D.Item` from its rules and input occurrences. Use `D.weighted_cons(item, truth,
tail)` and `D.weighted_nil` to build the `D.WeightedItems` input. Only true rows
are available as facts. A row's zero-based position includes any preceding false
rows. The witness operations accept auxiliary judgments and span judgments as
goals.

| Computation | Argument order |
| --- | --- |
| `D.Certificate.search` | Facts, goal, positive item limit, positive work limit, then one `Int` per budget, then a [`D.SearchOrder`](#the-order-of-a-search) |
| `D.Certificate.check` | Facts, goal, certificate, then one `Int` per budget |
| `D.Certificate.check_step` | Goal, rule name as `String`, ordered premises as `D.Item[Fin n]` |

On a lexical deduction, pass the sentence tensor first to `D.Certificate.search`
and `D.Certificate.check`. The static lexicon contributes one occurrence for each
entry matching a token at its position. `D.Certificate.check_step` checks the
rule with the given premises as hypotheses and does not search for subproofs.

All three computations return `D.WitnessResult`. Search returns
`D.WitnessResult.Proved(certificate)` at the first discovery of the goal. It
returns `D.WitnessResult.Refuted` once the closure under the rules and the
declared `depth` is complete without the goal, or when a
[finite model of the rules](#refutation-by-a-finite-model) refutes the goal. It
returns `D.WitnessResult.Incomplete(reason)` when the item or work limit of the
query cuts the closure off and no such model is found. A malformed query gives
`D.WitnessResult.Invalid_query(reason)`. The checkers return
`D.WitnessResult.Valid` or `D.WitnessResult.Invalid_certificate(path, reason)`
and use `D.WitnessResult.Invalid_query` for malformed certificate-checking
inputs. The order of a search is `D.SearchOrder.Earliest` or
`D.SearchOrder.Latest`. A path uses `D.CertificatePath.root` and
`D.CertificatePath.child(index, tail)` to identify a node by zero-based premise
positions. Two further families describe one use of a [structural law](#structural-laws):
`D.StructuralSubstitution`, the items its variables stand for, and
`D.StructuralPosition`, where in the item it applies. Every deduction with
these members has both, whether or not it is taken modulo laws, so generic code
can name them at any deduction. Exhausting QIEC execution fuel raises an execution error.

The `D.Certificate` constructor for rule `r` is `D.Certificate.rule.r`. Its
fields hold the conclusion item, the ground bindings in telescope order, and
the child certificates in source premise order. An instance of a rule schema,
whose presentation name joins the rule and its judgment forms with `@`, has
one member segment per part: `shape@span` becomes `D.Certificate.rule.shape.span`.
`D.Certificate.fact(item, occurrence)` records a true row in the caller's facts.
`D.Certificate.lexical(item, position, entry)`, which only a deduction with a
lexicon has, records a lexical occurrence by its zero-based token position and
lexicon entry ordinal. Premise-free rules have
their own rule constructors. Certificate checks reconstruct a shared rule
substitution, evaluate the rule's guard, and require each rule conclusion to
respect the declared `depth`. They accept finite derivations independently of
the search order and its limits.

A deduction provides these members only when the program names one of them.
Every member lies below `D.Certificate`, `D.CertificatePath`, `D.SearchOrder`,
`D.WitnessResult`, `D.StructuralSubstitution`, or `D.StructuralPosition`, so an atom such as `Proved` or a rule such as `search`
never shares a name with a generated member. The supported rules have closed
premises, checked guards, and constructor slots that preserve their judgment
sorts. A deduction outside this fragment, one weighted in another semiring,
or one whose terms embed numerals or binder levels reports a diagnostic at the
first reference to the surface, with the reason. The checked interpreter runs
these queries. An emitter without this runtime reports a capability diagnostic.
See [Finding and replaying a finite proof](../../guides/deduction.md#finding-and-replaying-a-finite-proof).

### The order of a search

The last argument of `D.Certificate.search` says which of the open items, those concluded and not
yet used, the search takes next: `D.SearchOrder.Earliest` takes the one that arrived earliest,
and `D.SearchOrder.Latest` the one that arrived latest. Under [budgets](#bounded-uses-of-a-rule),
an item that has spent less is always taken first, and the order chooses among those that have
spent the same.

Taking the earliest item first settles every alternative at one height before any at the next.
Taking the latest first follows one alternative to its end, which reaches a first proof sooner
where many alternatives each lead to one. A question below has two alternatives one lower, and
every question at height 0 has an answer. At height 12 there are 8191 questions, of which one
branch holds 13:

```qvr
import std.semiring

object Domain : FinSet 1

family Path : Type deriving (Eq, Show)
    constructor Root : Path
    constructor First : Path -> Path
    constructor Second : Path -> Path

deduction Tree[W = std.semiring.Boolean] : Domain -> Domain
    constructor need : Nat, Path -> Item
    constructor done : Nat, Path -> Item
    rule ask_first : need(N + 1, P) |- need(N, First(P))
    rule ask_second : need(N + 1, P) |- need(N, Second(P))
    rule leaf : need(0, P) |- done(0, P)
    rule by_first : need(N + 1, P), done(N, First(P)) |- done(N + 1, P)
    rule by_second : need(N + 1, P), done(N, Second(P)) |- done(N + 1, P)

define answered(height : Int, order : Tree.SearchOrder) : Bool !{} =
    let facts = Tree.weighted_cons(Tree.need(height, Root), true, Tree.weighted_nil)
    let found <- Tree.Certificate.search(facts, Tree.done(height, Root), 100000, 1000, order)
    case found
        Tree.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "one branch answers the root" =
    expect answered(12, Tree.SearchOrder.Latest)
    expect not answered(12, Tree.SearchOrder.Earliest)
```

The closure is the same set of items in either order, so a search that completes it gives the same
refutation, and `D.Certificate.check` accepts a proof found in either. Where the item or work limit
cuts the search, the order can change which goals are decided. The chart queries (`D.goals`,
`D.closure`, a parse) complete the closure and take no order.

### Schematic rules

A variable that occurs in a rule's conclusion and in none of its premises is
*schematic*. The rule stands for its instances at every value of the variable,
so its conclusion is derivable whatever term the variable denotes. In the rule
below, `specialize` derives `need(pred(T), goal)` for every item `T`, and
`axiom` reads the instance `c` back.

```qvr
import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, all, goal, c
    constructor pred : Item -> Item
    rule specialize : need(all, goal) |- need(pred(T), goal)
    rule axiom : need(pred(c), goal) |- done(all, goal)

define proved() : Bool !{} =
    let facts = G.weighted_cons(G.need(G.all, G.goal), true, G.weighted_nil)
    let result <- G.Certificate.search(facts, G.done(G.all, G.goal), 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false
```

`D.Certificate.search` runs schematic rules by
[unification](https://en.wikipedia.org/wiki/Unification_(computer_science)).
An item it admits may hold *metavariables*, and stands for every ground item
it has as an instance. A rule fires on admitted items by the most general
unifier of its premises with them (with the occurs check), and an item is new
unless an admitted item equals it up to a renaming of its metavariables. The
goal is proved by the first admitted item it is an instance of. The
certificate is that item's derivation instantiated to the goal, with every
metavariable the goal leaves open at the least closed term of its sort: the
term with the fewest constructors, `0` for a number and `""` for a string. Certificates are
ground, so `D.Certificate.check` and `D.Certificate.check_step` replay them
as any other, binding a schematic variable by matching the rule's conclusion.

`Refuted` is sound: every derivable ground item is an instance of an item the
closure admits, so a closure that finishes without the goal shows the goal
has no derivation. The closure up to renaming may be infinite, in which case
the item or work limit ends the search, and only a
[finite model](#refutation-by-a-finite-model) can then refute the goal.

A schematic variable has to range over terms whose identity search can decide
without knowing them. Each of the following is refused, with the diagnostic
quoted:

| Refused | Diagnostic |
| --- | --- |
| a semiring other than Boolean | `rule 'r' concludes with 'T', which no premise binds; a schematic rule stands for infinitely many ground instances, so only the Boolean semiring gives it a meaning, ...` |
| a `depth` bound | `...; the depth bound is checked when an item is concluded, and instantiating a schematic variable later deepens it` |
| a schematic `Int` | `the conclusion of 'r' uses the number 'N', which no premise binds; a schematic variable must be a term, ...` |
| a guard reading a variable a premise may bind to an open term | `the side condition of 'r' reads 'X', which a premise may bind to a term a schematic rule left open; a condition is decided on ground terms only` |
| arithmetic on such a variable | `rule 'r' does arithmetic on 'N', which may be a term a schematic rule left open; arithmetic is decided on numbers only` |
| hypothetical premises in the same deduction | `the conclusion of 'r' uses 'T', which no premise binds, and the deduction has hypothetical premises, ...` |
| a sort with no closed term | `rule 'r' concludes with 'T', which no premise binds, at S, which has no closed term` |
| under structural laws, a sort the laws rewrite or contain | `rule 'r' concludes with 'T', which no premise binds, at D.Item, which the structural laws of 'v' rewrite or contain` |
| a chart query (`G.goals`, `G.closure`, `G.run`, `parse`) | `deduction 'G' cannot provide 'G.closure': rule 'r' concludes with 'T', which no premise binds; a chart holds ground items, ...` |

The guard, arithmetic and scope refusals follow a groundness analysis: a
variable is open when it is schematic, or when every premise occurrence of
it lies in an open slot, since one occurrence in a slot no item leaves open
fixes it to a ground value; a slot of a judgment is open when some rule
concludes an open variable there.

A schematic variable may be scoped
([Scoped rule variables and world numbers](#scoped-rule-variables-and-world-numbers)),
and its sort may have binders, but it stands for a term, not a body: a
conclusion that instantiates it is refused with `the conclusion of 'r'
instantiates 'M', which no premise binds; a schematic variable stands for a
term, and a body to instantiate comes from a premise`. The least term a
certificate puts for an open metavariable is closed, so it satisfies every
scope.

Under [structural laws](#structural-laws), a schematic variable is admitted
when its sort is neither rewritten by the laws nor contains a sort they
rewrite. Unification modulo the laws then reduces to enumerating the members
of the class of the item with the schematic subterms cut out, as matching
does, and unifying what remains syntactically, which finds every unifier.

### Bounded uses of a rule

The pragma `#[uses = b]` bounds the number of times a rule is applied on each
branch of a derivation by the value of the budget `b`, which the query
supplies. The count of a derivation is read per branch: an input counts zero,
and a rule application counts the maximum of its premises' counts plus one
for each budget its rule names. A derivation is admitted when its count is
within the budget. In the calculus below, contraction copies a structure
once per use, so `a ⊢ a • a` needs one use of `copy`.

```qvr
import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Times : Formula, Formula -> Formula

deduction C[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    constructor alt : Item, Item -> Item
    rule demand : need(G, X) |- sub(G)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule times_open_left : need(node(X, Y), Times(A, B)) |- need(X, A)
    rule times_open_right : need(node(X, Y), Times(A, B)) |- need(Y, B)
    rule times_intro : need(node(X, Y), Times(A, B)), done(X, A), done(Y, B) |- done(node(X, Y), Times(A, B))
    rule alt_goal : need(G, X), alt(G, Z) |- need(Z, X)
    rule alt_done : alt(G, Z), done(Z, X) |- done(G, X)
    rule copy : sub(X) |- alt(X, node(X, X)) #[uses = copies]

define copied(copies : Int) : C.WitnessResult !{} =
    let a = Atom("a")
    let facts = C.weighted_cons(C.need(C.hyp(a), Times(a, a)), true, C.weighted_nil)
    C.Certificate.search(facts, C.done(C.hyp(a), Times(a, a)), 1000, 100000, copies, C.SearchOrder.Earliest)
```

`D.Certificate.search` and `D.Certificate.check` take one `Int` after their
limits, or after the certificate, for each budget the deduction's rules name, in the
order of the budgets' names. A negative budget gives `Invalid_query`. Search returns
`Proved(certificate)` when the goal has a derivation within the budget. It
returns `Refuted` only when the goal has no derivation at any budget, which it establishes in
one of two ways. First, the closure within the budget may be complete with no derivation of an
item it does not otherwise reach cut by the bound, in which case a larger budget derives no new
item. Second, a finite model of the rules may hold the facts and not the goal
([below](#refutation-by-a-finite-model)). Otherwise the search returns `Incomplete(reason)`, and
the reason states the budget or the limit at which it stopped. Above, `copied(0)` is incomplete
at `copies = 0`, since the goal has a derivation with one copy, and `copied(1)` is proved. The
goal `a ⊢ b` is refuted at every budget, even though each budget cuts items that a larger one
would reach.

#### Refutation by a finite model

A search that stops before it decides its goal, at a budget or at the item limit, looks for a
finite model of the rules. A model that refutes the goal does so whatever stopped the search. At the
work limit no work is left for a model, and the answer is `Incomplete`.

A finite model gives each term one of finitely many states, computed from the states of its
subterms. The set of states that hold is the least one that contains the facts and is closed
under every rule. Since a rule instance maps to an assignment of states to the rule's variables,
the set contains the state of every derivable item, whatever the number of uses of a rule. A goal
whose state it lacks is thus refuted.

We read terms in two ways. In the first, the state of a term is its set of *leaves*: the strings
and the constructors with no term below them. In the calculus above, `copy` doubles a structure
without changing its leaves, so the copies add no state. The least set has no `done(G, X)` in
which `a` is the only leaf of `G` and `b` the only leaf of `X`, so `a ⊢ b` fails. In the second,
the state is the outermost constructor with the leaves of each argument. Structural laws hold in
either model, since the states that a law equates are merged.

The model ignores whatever could keep a rule from applying: a `when` condition, a scope, the depth
bound and the budget itself. A computed value, a term matched through a view and a term built by
substitution can have any state. Thus a model never refutes a derivable goal. It can fail to
refute an underivable one, in which case the answer is `Incomplete`. No procedure decides every
goal: rules of this kind can encode any
[Horn clauses](https://en.wikipedia.org/wiki/Horn_clause) over terms, whose consequences are
[undecidable](https://en.wikipedia.org/wiki/Undecidable_problem) in general. The search for a
model spends at most 200,000 units of the work the query has left.

[`refutation_defect`][quivers.qiec.finite_refutation.refutation_defect] checks a model against the
rules, the laws and the facts before the query answers.

`D.Certificate.check` recomputes each node's count from its children and
returns `Invalid_certificate` at the first node, from the leaves up, whose
count exceeds the budget. The chart queries (`D.goals`, `D.closure`, a
parse) supply no budget, so a deduction with a bounded rule refuses them at
the first reference, and its finite witnesses, as every deduction's, need the
Boolean semiring. Code over a deduction bound refuses an instance with a
bounded rule, since the bound's queries take no budget. The search over
schematic rules does not count uses and refuses a bound.

## Interpreting certificates

An `interpret` declaration over a deduction whose proofs are its finite
certificates folds each certificate into a value, one clause per rule. The
same reading a lexical deduction gives its spans is thus available to a
calculus whose proofs are rule trees.

```qvr
import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done, both, a, b, c
    rule identity : need(X) |- done(X)
    rule widen : need(b) |- need(a)
    rule pair : need(b), need(c) |- both

interpret size : G -> Int
    rule identity = one_premise
    rule widen = one_premise
    rule pair = two_premises
    axiom fact = leaf

define one_premise(child : Int) : Int !{} =
    return child + 1

define two_premises(left : Int, right : Int) : Int !{} =
    return left + right + 1

define leaf(item : G.Item) : Int !{} =
    return 1
```

| Clause | The operation takes |
| --- | --- |
| `rule r` | the premise values in the rule's order, or the rule's bindings in telescope order followed by the premise values |
| `axiom fact` | a prefix of the fact's item and its zero-based position among the facts |
| `axiom lexical` | for a deduction with a lexicon, a prefix of the item, the token position, and the lexicon entry |
| `rule l`, for a structural law `l` | the value of the item a step converts, or that value followed by the step's direction, substitution, and position |

`size(proof)` then applies the fold to a certificate that
`G.Certificate.search` returns. Every rule and every structural law needs a
clause. Whether a value is invariant under a law cannot be read off the
operations' types, so a clause whose operation returns its value unchanged
states that the law leaves values alone. The fold reads a certificate without
checking it; `G.Certificate.check` decides whether it proves its item.

A certificate's leaves are its facts and, for a deduction with a lexicon, its
lexical axioms. A search takes facts beside any sentence, so every deduction's
certificates can have fact leaves, and every interpretation of certificates
has an `axiom fact` clause. A deduction with a lexicon whose one judgment is
`span` also has span proofs, the indexed family `D.SpanProof`, whose lexical
leaf is `axiom span` (see
[Interpreting a proof](../../guides/deduction.md#interpreting-a-proof)). An
interpretation of such a deduction folds the family whose leaves its clauses
name: `axiom fact` and `axiom lexical` make it a fold of the certificates,
`axiom span` a fold of the span proofs, and an interpretation naming leaves of
both is refused. One module may declare both.

```qvr
import std.semiring

object Token : FinSet 2

deduction Words[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, A, B, S, word
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "left" : A = word
        "right" : B = word

interpret size : Words -> Int
    rule join = pair
    axiom fact = given
    axiom lexical = leaf

define pair(left : Int, right : Int) : Int !{} =
    return left + right + 1

define given(item : Words.Item, index : Int) : Int !{} =
    return 1

define leaf(item : Words.Item, position : Int, entry : Int) : Int !{} =
    return 1

define read(tokens : String[Fin 2]) : Int !{} =
    let result <- Words.Certificate.search(tokens, Words.weighted_nil, Words.span(0, 2, Words.S), 10, 100, Words.SearchOrder.Earliest)
    case result
        Words.WitnessResult.Proved(proof) =>
            size(proof)
        _ =>
            return 0

test "a two-word certificate has two lexical leaves and one join" =
    expect read(["left", "right"]) == 3
```

### Interpreting the certificates of a parameter

An interpretation may name the deduction parameter of a
[functor](signatures-and-functors.md#functors). It is checked once, at the
functor, and each application gives the interpretation of its argument.

<!-- compile: qiec -->
```qvr
import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a, b
    rule open : need(a) |- done(a)

deduction Short[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

deduction Long[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps
    rule chain : done(a), need(b) |- done(b)

module Sizes(K : Deduction[W = std.semiring.Boolean] extends Steps)
    export interpret size : K -> Int
        rule open = above
        rule chain = beside
        axiom fact = given

    define given() : Int !{} =
        return 1

    define above(child : Int) : Int !{} =
        return child + 1

    define beside(left : Int, right : Int) : Int !{} =
        return left + right + 1

    export define measure(goal : K.Item) : Int !{} =
        let facts = K.weighted_cons(K.need(K.a), true, K.weighted_cons(K.need(K.b), true, K.weighted_nil))
        let result <- K.Certificate.search(facts, goal, 10, 100, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(proof) =>
                size(proof)
            _ =>
                return 0

module ShortSizes = Sizes(Short)
module LongSizes = Sizes(Long)

test "one interpretation measures the proofs of both" =
    expect ShortSizes.measure(Short.done(Short.a)) == 2
    expect ShortSizes.measure(Short.done(Short.b)) == 0
    expect LongSizes.measure(Long.done(Long.b)) == 4
```

At the functor, the bound's rules, its structural laws and `axiom fact` each
need a clause, whose operation takes what the table above says with the
parameter's items held abstract. A clause may also name what only an extension
of the bound has: `rule chain` above, a structural law, or `axiom lexical`. Its
operation is checked there for its result type and its effects, and the
functor's body may call `size` at the row that all the clauses give.

An application gives the interpretation of its argument with the clauses that
name a rule, law or leaf of it, exactly as if they were written over the
argument. A clause that names nothing in the argument is unused there. A rule,
law or lexicon of the argument with no clause is refused at the application
(`signature-mismatch`), and the refusal lists both the slots left without a
clause and the clauses that name nothing in the argument. So an interpretation
with clauses beyond its bound narrows the deductions its functor takes, and the
functor's interface says so: [`qvr doc`](execution-and-tooling.md) lists
`interprets rule chain of K beyond Steps, in size` after its declaring line.

The bound must give the [finite witnesses](#finite-boolean-witnesses), as a
Boolean instance does; over any other bound the interpretation is refused with
the reason (`name-unknown`). A `case` on a parameter's certificates needs a last
case (`_ =>`), since the rules of an extension are not named there.

## Inline rule guards

Place `when CONDITION` after a rule's conclusion. The condition must return `Bool` and
can refer to variables bound by the rule and to the deduction's atoms and item
constructors. A deduction that extends the signature inherits the guard.

```qvr
deduction signature Distinct deriving (Eq)
    atoms item, distinct
    rule different : item(X), item(Y) |- distinct(X, Y) when X != Y
```

A guard decides whether a rule instance belongs to the deduction, so the chart stays
the [least fixed point](https://en.wikipedia.org/wiki/Least_fixed_point) of its rules only when that decision is a function of the matched
values. A guard is therefore *decidable*, *pure* and *total*: it compares only values
whose equality is decidable, it performs no effect, and it terminates on every argument
without failing. Each variable reaches the guard at the type of the slots it fills:

| A variable that fills | is read at |
| --- | --- |
| a position, or an `Int` slot or field | `Int` |
| a `String` slot or field | `String` |
| a slot or field of a declared family | that family, applied as the slot writes it |
| an item slot | the deduction's `Item` type |

Every value a deduction holds has decidable equality, since an item's slot holds `Int`,
`String` or a closed family of such values (a `Real` field is refused where the item is
declared), so a guard may read any of them. Its body may use `==` and `!=` on any of these
types, the total `Int`, `Bool` and `String` primitives, literals, constructors of the
deduction and of the families it reads, tuples of these values and their projections,
`if`, and `case` with or without a motive. It may
not perform an effect or apply a primitive outside whose domain some arguments fall, such
as integer division. A guard that does is refused with the construct it uses and this list.

A guard may call a pure computation of its module, including a member of a module
parameter (`P.permitted(...)`). A call of a computation that reaches no cycle of calls is
inlined, and the inlined body is checked as one guard. A call of a recursive computation
stays a call when the [size-change check](computations.md#totality) proves the computation
total, as it does for a computation that recurs on the fields of the value it was given.
The deduction then carries the recursive computations its guards reach, each checked in
the same fragment as a guard but free to return any carrier, and the chart and the
certificate search and check decide the guard by running them. The kernel derives the
carried computations from the module again and proves them total again, so a
presentation cannot carry a body the module does not define. A cycle of calls along
which no argument decreases is refused, and the refusal reports the call and the cycle.

A recursive helper may take static arguments. Each call from a guard fixes
those arguments, and Quivers checks the resulting parameter types, body and
result at that instance. Two calls can choose different types. A recursive
cycle must return to the same static arguments so that the checker can
enumerate the instances it has to check.

Below, `target` walks to the category that remains after a functor's arguments are taken,
recurring on a field of the category it was given, and crossed composition is licensed
only when both functors share a target:

```qvr
import std.semiring

object Token : FinSet 2

deduction Same[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms S, x, y, z, Fwd, Bwd, span, w
    rule backward_same : span(I, K, Fwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(X, Z)) when target(X) == target(Y)
    lexicon
        "g" : Fwd(Fwd(x, y), z) = w
        "f" : Bwd(Bwd(x, y), Fwd(x, y)) = w

define target(t : Same.Item) : Same.Item !{} =
    case t
        Same.Fwd(a, _) =>
            target(a)
        Same.Bwd(a, _) =>
            target(a)
        _ =>
            return t
```

The check is sound and incomplete: a guard that calls a recursive computation the check
does not prove total is refused even when the computation terminates.

A signature states a member's type and not that it terminates, so a functor's body cannot
prove its guard total on its own. The [checking program](../../semantics/functors.md), which
checks the body once at its parameters' signatures, holds each member of a module parameter
as an *abstract computation*: declared at its specified type, with no body to run. There a
guard's call of `P.permitted` stays a call, and the guard is checked relative to it, as a
pure computation from carriers to a carrier. Each application then fixes the module
parameter, so each instance's guard calls the argument's member, inlined or kept as a call
as above, and is checked as above.
An instance whose member is recursive without a decrease the size-change check finds, or
applies a primitive that is not total, is refused at that instance, and the refusal reports the member:

```qvr
import std.semiring

signature Permits
    define permitted(rule : String) : Bool !{}

module Allow
    export define permitted(rule : String) : Bool !{} =
        return rule != "backward"

object Token : FinSet 2

module Licensing(P : Permits)
    export deduction Licensed[W = std.semiring.Boolean] : Token -> Token [start=S]
        atoms S, NP, Bwd, span
        rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when P.permitted("backward")

module Forward = Licensing(Allow)
```

```qvr
import std.semiring

object Domain : FinSet 1

deduction Names[W = std.semiring.Boolean] : Domain -> Domain [start=ok]
    atoms ok, Cat, span, differ
    constructor nm : String -> Item
    constructor word : Int, Int, Item -> Item
    rule entry : word(I, J, F) |- span(I, J, F)
    rule apart : span(I, K, Cat(nm(A))), span(K, J, Cat(nm(B))) |- differ(I, J) when A != B
```

Here `A` and `B` are strings, and `apart` derives `differ(0, 2)` from two words with
different names. Writing `Cat(A)` instead compares two items, each holding a string.

A guard is composed with its rule. When a deduction extends a signature, the
signature's guard reads the rule's own variables even if the deduction declares an
atom spelled like one of them: the variable is renamed apart in the rule's patterns
and in its guard alike.

To call a separately defined guard, use `#[guard=NAME]` in place of `when CONDITION`.
`NAME` is a computation of the deduction's module whose parameters are the rule's
variables in the order its telescope binds them, each at the type above. A guard all of
whose parameters are `Int` takes the rule's positions and integers alone, in the same
order.

## Computed conclusions

A conclusion may compute a value its item holds. Where the conclusion's constructor
declares a number, a string or a data value, the rule writes an expression of the
variables its premises matched: a sum with `+`, or a call of a pure, total computation.
Below, `merge` concatenates two yields and adds their sizes, and `pass` calls a
computation on a category:

```qvr
import std.semiring

object Token : FinSet 1

family Cat : Type deriving (Eq, Show)
    constructor Sentence : Cat
    constructor Phrase : Cat
    constructor Slash : Cat, Cat -> Cat

define target(c : Cat) : Cat !{} =
    case c
        Slash(result, _) =>
            return result
        other =>
            return other

deduction Yields[W = std.semiring.Boolean] : Token -> Token
    constructor said : String, Int, Cat -> Item
    rule helps : |- said("helps ", 5, Slash(Sentence, Phrase))
    rule him : |- said("him", 3, Phrase)
    rule merge : said(S, M, Slash(X, Y)), said(T, N, Y) |- said(S + T, M + N, X)
    rule pass : said(S, N, C) |- said(S, N, target(C)) when C != target(C)

define derives(goal : Yields.Item) : Bool !{} =
    let result <- Yields.Certificate.search(Yields.weighted_nil, goal, 20, 1000, Yields.SearchOrder.Earliest)
    case result
        Yields.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a sentence is the concatenation of its parts" =
    expect derives(Yields.said("helps him", 8, Sentence))
    expect not derives(Yields.said("himhelps ", 8, Sentence))
    expect derives(Yields.said("helps ", 5, Sentence))
```

The rule matches its premises, evaluates the expression at the values they bound, and
concludes the item that holds the result. Items are compared by their values, so two
instances whose expressions have one value conclude one item, and the weights of both
add up there. The value takes no part in the choice of an instance: a `when` condition
reads the rule's variables and may write the expression again, and a learned weight is
keyed by those variables.

An expression in a conclusion is checked as a [guard](#inline-rule-guards) is, except
that its result has the type of the slot it fills. It thus reads every variable at the
type of the slots that variable fills, may call a member of a module parameter, and may
call a recursive computation that Quivers proves total, one defined by a derived `fold`
among them. In a `Nat` slot the value is a
position, and an instance whose expression is negative concludes nothing. A name the
deduction declares as an atom or a constructor stands for that symbol, even where a
computation in scope has the same name. A data constructor is written in an
expression, and in a `when` condition, by each name it has in a pattern
([Data in item slots](#data-in-item-slots)): `have(X) |- got(Slash(X, Phrase))`
concludes an item that holds the term.

An expression may call the computations a declaration generates, by their own names or
through a computation of the module:

| Generated for | A rule may call | A rule may not call |
| --- | --- | --- |
| a [derived class](meta-and-deriving.md#deriving) of a family, or of the items of another deduction | `eq`, `ord`, `constructor_index`, `show`, `fold`, `map`, `traverse`, `quote`, `include` | `hash`, whose remainder by a number is not a total primitive; `show` of a family with an `Int` field, since `int_to_string` is not total either; `arbitrary`, whose recursion follows no part of its arguments |
| a [`syntax`](object-languages.md#generated-term-operations) | `shift.V`, `subst.V`, `instantiate.V`, `occurs.V`, `eq`, `ord`, `show`, `embed` | `hash`, and `show` of a syntax that has an integer data sort or binds a variable, which prints a number |
| the [equations](object-languages.md#equations) of a syntax | `rewrite`, `rewrite.r`, `step`; `build.C`, `normalize` and `equal_modulo` under `strategy=nodewise`, when the size-change check proves them total ([Equations and normalization §8](../../semantics/equations.md#8-generated-computations)) | `normalize` and `equal_modulo` under `innermost` and `outermost`, which normalize a contractum that is no part of the term they were given |
| a [`judgment`](object-languages.md#judgments), an encoder, a decoder, a loss, a deduction's queries, a parser, a query of a relation, a program | none | all of them: they run under a handler, and an expression performs and handles no effect |

The members of another deduction's items are called through a computation of the module.
What a splice declares and what an application of a module exports is called as any other
computation. Each refusal is located at the rule or at the call, and reports the
computation and the reason.

Below, `mirror` exchanges the subtrees of every node with the fold that `deriving`
generates, and the rule concludes the mirror image of the tree it matched:

```qvr
import std.semiring

object Token : FinSet 1

family Tree : Type deriving (Eq, Fold)
    constructor Leaf : Tree
    constructor Node : Tree, Tree -> Tree

define mirror(t : Tree) : Tree !{} =
    Tree.fold[Tree](leaf, node, t)
where
    define leaf(nothing : Unit) : Tree !{} =
        return Leaf
    define node(left : Tree, right : Tree) : Tree !{} =
        return Node(right, left)

deduction Flip[W = std.semiring.Boolean] : Token -> Token
    constructor have : Tree -> Item
    constructor got : Tree -> Item
    rule tree : |- have(Node(Node(Leaf, Leaf), Leaf))
    rule flip : have(T) |- got(mirror(T))

define derives(goal : Flip.Item) : Bool !{} =
    let result <- Flip.Certificate.search(Flip.weighted_nil, goal, 20, 1000, Flip.SearchOrder.Earliest)
    case result
        Flip.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the mirror image is derived" =
    expect derives(Flip.got(Node(Leaf, Node(Leaf, Leaf))))
    expect not derives(Flip.got(Node(Node(Leaf, Leaf), Leaf)))
```

A premise matches values and computes none, so an expression in a premise is refused. A
rule that relates a premise's value to a computed one binds the value to a variable and
compares the two in its condition: `said(U, N, X), said(S, M, Y) |- ... when U == S + "."`.

A deduction under [structural laws](#structural-laws) compares items up to
the laws, and one item of a class stands for the others. An expression there may read
numbers, strings and data values, and is refused when it reads an item, since its value
could differ between two items of a class.

| Refused | Diagnostic |
| --- | --- |
| an expression in a premise | `` `I + J` is an expression written where a rule matches a value... `` |
| a variable no premise binds | ``rule 'r' computes `I + J` from 'J', which no premise binds...`` |
| a sum in a slot of items | ``rule 'r' writes `I + I`, a sum, in a slot that is not declared to hold a number or a string...`` |
| a computation that performs an effect, or that Quivers does not prove total | ``rule 'r' computes `f(I)`: computation 'D.value_r_0' reaches a recursive computation that Quivers does not prove total...`` |
| an item read under structural laws | `... an item stands for every item its class holds, and a value computed from one of them need not agree on the others...` |

## Rule schemata

```qvr
index Dir = Fwd | Bwd

object Word : FinSet 32

deduction CCG : Word -> Word [start=S, depth=7]
    atoms S, NP, N, Fwd, Bwd, span
    rule forward[n : Nat, e : Dir] : span(I, K, Fwd(X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
    rule backward[n : Nat, e : Dir] : span(I, K, Y |e Z ... n), span(K, J, Bwd(X, Y)) |- span(I, J, X |e Z ... n)
    rules forward[n <= 2] where n > 0 || e == Fwd, backward[n <= 2] where n > 0 || e == Bwd
    lexicon
        "Mary" : NP = NP
        "might" : Fwd(Bwd(S, NP), Bwd(S, NP)) = S
        "give" : Fwd(Fwd(Bwd(S, NP), NP), NP) = S
```

A rule with a static telescope is a schema. Its parameters range over `Nat`, `Bool`
(`false` and `true`), or a declared index sort whose constructors are all nullary (the values in
declaration order). A `rules` line names schemata in scope (the deduction's own and its
signatures') and instantiates each at every assignment its constraints admit:

- `p in Dir` keeps the values of `p`'s sort, and `p in {Fwd}` the listed ones;
- any other bracketed constraint, and the `where` condition, is a Boolean expression over the
  parameters and the index values, with `==`, `!=`, `<`, `<=`, `>`, `>=`, `+`, `-`, `*`,
  `&&`, `||`, and `not`;
- an equation `Y == t` in any of these conditions restricts a variable of the schema to a term
  ([Restricting a schema by terms](#restricting-a-schema-by-terms));
- a `Nat` parameter is bounded by a bracketed `n <= k`, `n < k`, or `n == k`, and refused
  without one.

An instance replaces each parameter in the schema's patterns by its value: an index value is the
atom of the same spelling, as an argument or as the head of an application (`e(X, Y)` is
`Fwd(X, Y)` at `e = Fwd`), and a numeral is a numeral pattern. The spine `Y |e Z ... n` is `Y` at
`n = 0` and `e(...e(Y, Z_1)..., Z_n)` otherwise; every spine over one sequence variable in a rule
has one length, so a premise and the conclusion share `Z_1` through `Z_n`. The instances above
are application, harmonic and crossed composition, and their degree-two generalizations in both
directions: exactly the ten hand-written rules, with the same charts.

Each instance is named after the schema and its values, `forward_1_Bwd`, and is an ordinary rule
of the deduction. An instance named like another rule is refused, and so are two instances of one
schema that are the same rule up to the names of their variables (above, `forward` at `n = 0`
would otherwise be one rule for each slash), since the chart would count every derivation by it
twice. `extends S[n <= 1]` keeps, of the instances of schemata declared in `S` or a signature it
extends, those that satisfy the constraint; a constraint that mentions no parameter or variable of
those schemata is refused. A schema no `rules` line names contributes no rule.

A slash spine is a pattern of a schema only; anywhere else it does not parse.

### The terms an index denotes

Suppose that we have one rule for each direction, and that the categories
in the rule record both a direction and a mode. Which constructor do we
apply when we instantiate the rule at `Fwd`? We can specify the answer once
for every rule of the signature.

```qvr
index Dir = Fwd | Bwd

deduction signature Directed
    sorts
        Mode : object
    atoms Plain : Mode
    constructor Forward : Mode, Item, Item -> Item
    constructor Backward : Mode, Item, Item -> Item
    formers Dir
        Fwd(X, Y) => Forward(Plain, X, Y)
        Bwd(X, Y) => Backward(Plain, Y, X)
    rule apply[e : Dir] : e(X, Y), Y |- X
    rules apply[e in Dir]
```

The first premise of `apply_Bwd` is `Backward(Plain, Y, X)`. Note that
the clause fixes the mode and reverses the arguments. A clause may also
name a constant, in which case we omit the parentheses.

Each value of the finite index sort must have exactly one clause. A spine
uses the clause at each application. Conditions on `e`, instance names,
and indices of shared weights still refer to the index value. A signature
that extends `Directed` inherits these clauses.

### Restricting a schema by terms

A grammar may apply a rule to some categories only. A condition that equates a variable of the
schema with a term keeps the instances of that shape:

```qvr
index Dir = Fwd | Bwd

object Word : FinSet 32

deduction Restricted : Word -> Word [start=S]
    atoms S, NP, PP, Fwd, Bwd, span
    rule apply[e : Dir] : span(I, K, e(X, Y)), span(K, J, Y) |- span(I, J, X)
    rules apply[e in {Fwd}] where Y == NP || Y == Fwd(PP, NP)
    lexicon
        "runs" : Fwd(S, NP) = S
        "kim" : NP = NP
```

The line above gives two rules, `apply_Fwd_Y_NP` and `apply_Fwd_Y_Fwd_PP_NP`, and the first is

```text
span(I, K, Fwd(X, NP)), span(K, J, NP) |- span(I, J, X)
```

At each assignment of the parameters, the conditions of the `rules` line and of `extends S[...]`
reduce to alternatives, each a set of equations. An alternative gives the instance with the most
general solution of its equations put in its premises, its conclusion and its `when` condition; one
that no terms satisfy, such as `X == Fwd(X, Y)`, gives none. An alternative whose instances another
alternative also has adds no rule.

A side of an equation is a term of the schema's patterns: a variable, a parameter, a symbol, a
constructor of the data the items hold, either of these applied to terms, a number, a string, or a
position `N + 1`. `Z_2` is the second name of a sequence `Z ... n`, and the instances too short to
have it are dropped. The names are read where the constraint is written, so `extends S[Y == NP]`
refers to an atom of the extending deduction.

An instance's name ends in each variable the equations solve, in the order the patterns bind them,
followed by its term with the symbols joined by underscores.

| Refused | Diagnostic |
| --- | --- |
| a name that is no parameter, variable or symbol in scope | `'NQ' is no parameter or variable of the schema 'apply', and no symbol in scope` |
| a name that is both a variable of the schema and a symbol | `'Y' is a variable of the schema and a symbol in scope at the constraint, so the constraint does not say which it means; rename one of them` |
| an index value that a pattern of the schema binds as a variable, as `Fwd` in `e(X, Fwd)` when the deduction declares no symbol `Fwd` | ``'Fwd' is an index value and a variable of the schema's patterns, so `e == Fwd` does not say which it means; rename the variable, or declare the name as an atom of the deduction that writes the schema`` |
| a negated equation | `` `Y != NP` excludes a term, which no pattern states; write it in the schema's `when` condition, which is decided on each match `` |
| two alternatives with a common instance, neither containing the other | ``the constraints admit `Y == NP` and `X == S`, which have a common instance, and a derivation by it would count twice; make the alternatives exclude each other`` |
| a variable with a bounded sort, the variable that bounds it, one instantiated at terms, or any variable of a schema whose `guard` or `weight` option gives a computation | `` `T == c` restricts 'T', whose sort bounds the variables of what it matches `` |
| a term the variable's slot cannot hold | as in a rule, at the term |

### Name sequences

A spine folds its slash to the left, so it builds a category taking `n` arguments. Its dual, the
name sequence `z ... n`, folds an application to the right: written as the first of an
application's two arguments, `e(z ... n, B)` is `B` at `n = 0` and
`e(z_1, e(z_2, ... e(z_n, B)))` otherwise. Over a binder it abstracts `n` names, and a spine over
the same variable, with an application atom as its slash, applies a meaning to them in order.
The schema below uses the combinator $B^n$ to give forward composition a meaning at each degree.

```qvr
index Dir = Fwd | Bwd

object Word : FinSet 32

deduction Meanings : Word -> Word [start=S, depth=8]
    atoms S, NP, span, App, probably, gave, rex, kim
    binders Lam
    rule forward_application : span(I, K, Fwd(X, Y), F), span(K, J, Y, A) |- span(I, J, X, App(F, A))
    rule backward_application : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    rule compose[n : Nat, e : Dir] : span(I, K, Fwd(X, Y), F), span(K, J, Y |e Z ... n, G) |- span(I, J, X |e Z ... n, Lam(z ... n, App(F, G |App z ... n)))
    rules compose[n <= 2, e in {Fwd}] where n > 0
    lexicon
        "probably" : Fwd(S, S) = probably
        "gave" : Fwd(Fwd(S, NP), NP) = gave
        "Rex" : NP = rex
        "Kim" : NP = kim
```

At `n = 2`, `probably gave` derives `Fwd(Fwd(S, NP), NP)` with the meaning
`Lam(z_1, Lam(z_2, App(probably, App(App(gave, z_1), z_2))))`, that is
`λz1 z2. probably (gave z1 z2)`. Every sequence and spine over one variable in a rule has one
length, a name sequence anywhere but the first of two arguments is refused, and so is a sequence
whose names `z_1` through `z_n` the rule already uses. Like a spine, a name sequence is a pattern
of a schema only.

## Shared weights

`#[shared = F]` makes a rule's weight the learnable weight family `F`, one log weight that every
rule naming `F` reads, whatever its bindings; `#[shared = F(n, e)]` indexes the family by the
schema's parameters, so the instances that agree on `(n, e)` share a weight:

```text
rule forward[n : Nat, e : Dir] : ... #[shared = composition(n)]
rule backward[n : Nat, e : Dir] : ... #[shared = composition(n)]
```

Forward and backward composition of one degree then read one parameter, and its gradient is the
sum of the gradients of every instance that fires. The checked elaboration reads the family's
index as the parameter `<D>.family.composition[1]`; the compiled runtime keeps it in the
deduction's `families` parameter dictionary. A shared weight is a rule's whole learned weight,
so `shared` with `parent` or with a computed `weight` is refused.

### Weight modes

A signature's rules and a lexicon module's entries are unweighted; the deduction that extends
the signature or takes the module chooses, on each entry of its `extends` and `lexicon` lines:

```text
deduction Grammar : Word -> Word [start=S]
    extends English, Combinators[n <= 2] shared, Raising per instance
    lexicon Nouns per instance, Verbs
```

| mode | rules and schemata | polymorphic lexicon entries |
|---|---|---|
| (none) | unweighted | unweighted |
| `shared` | one learned weight per rule, read by every instance of a schema | one weight across the categories the entry is instantiated at |
| `per instance` | each instance `#[learnable]` | one weight per instantiation: the entry's family at the categories it takes, read alike under bounded and lazy instantiation |

A shared rule reads the family `[S,r]`, keyed by its declaring signature and its name, which no
written `#[shared = F]` can spell. Every weight belongs to the extending deduction's own
parameters, so two deductions extending one signature with one mode learn apart. A mode on a
signature's own `extends` line is refused, since weights belong to the deduction that extends
it, as are a rule or entry that its library already weighs (`learnable`, `shared`, `parent`,
`per_instance`) and a rule two `extends` entries weigh differently (`qiec-deduction`).

A signature's [lexical rule](lexical-entries.md#lexical-rules) has no instances, so either mode
makes it `learnable`: one weight, the family `__lexical_rule_<r>`, which each entry it derives
multiplies into its source entry's weight. A signature's template keeps its own options, since a
template's weight is a weight of the entries that name it.

## Generic code over extensions

<!-- compile: cumulative -->
```qvr
define category(module D : Deduction extends CCGCore, item : D.Item) : D.Item !{} =
    case item
        D.span(i, j, category) =>
            return category
        _ =>
            return item
```

`Deduction extends S` is the signature of every deduction extending `S`: its items are the item
family `Item` and the constructors from `S`, such as `D.span` and `D.Fwd` (and `D.bound`,
the bound-variable item, when `S` has binders), and the members every deduction provides
([below](#what-every-deduction-provides)). The body is checked
once against an item family with the core constructors and an unnamed constructor that
represents extensions, and only there. A case must also cover the extension constructor, with a
last case (`_ =>`). A case that covers only the core is refused where it is written
(`qiec-coverage`), whatever deductions it is applied to. The last case is never redundant at an
instance, even one that adds no constructor, and no instance judges the case's coverage or
redundancy again. A case that repeats a core case is still refused (`qiec-redundant`). A
constructor outside the core is
unknown (`name-unknown`). Each call `category(CCG, item)` is specialized at the deduction passed
([signatures and functors](signatures-and-functors.md#module-parameters-of-computations)); a
deduction that does not extend `S`, a module passed instead of a deduction, and a deduction that
types a core constructor's slots otherwise are refused (`signature-mismatch`).

A member derived for the items, such as the fold `deriving (Fold)` on `S` gives, is not part of
the bound. Each deduction declares its own, and an extension may add constructors, so the fold of
one deduction takes a case for a constructor that the fold of another lacks. Generic code that
names `D.Item.fold` is refused where it names it (`module-abstraction`). The bound admits items it does not name, so a
generic operation over `D.Item` has a case for them: a case analysis ends in `_ =>`, and the
[fold with the core's cases](#folding-with-a-signatures-cases), `D.Item.fold.S`, takes a function for
them; that case is the operation's content at an extension. A program folds the
items of a particular deduction `N` with a case for every constructor through its fold,
`N.Item.fold`, and generic code may build items of `D` with the core's constructors for such a
program to fold.

A constructor's slots are typed as `S`'s own declarations and rules type them. A slot that holds
data, such as the slot of `constructor hyp : Formula -> Item` or a slot the rules fill with a
`Formula`, holds that type in every extension and in the skolem. A slot a declared constructor
writes `Nat`, `Int` or `Item`, such as both slots of `constructor pair : Item, Item -> Item`, holds that
sort, a value of a `Nat` slot being read as an `Int`. A slot of an atom the rules fill with a
numeral or an offset (or a variable shared with such a slot) is `Int`; a slot they fill with an atom or an application, a
binder's bound variable, and any slot a variable connects to one, is an item; every other slot
belongs to an *open class*, the slots a shared variable connects, whose sort each extension fixes.
`span`'s first two slots are such a class in `CCGCore`: positions (`Int`) in a deduction reading a
sentence through a lexicon, items in one taking its axioms as input. Generic code holds an open
slot abstractly, so `category` and `D.span(j, i, category)` check while `j - i` is refused
(`module-abstraction`), and the same generic code runs on both kinds of extension. A deduction
matches when it gives every fixed slot the sort `S` gives it and every slot of an open class one
sort.

An atom `S`'s rules never mention has no arity in `S`: the category atoms and `span` of a
rule-free core that each extension lexicalizes are such *open atoms*. Generic code over `S` that
names one fixes its arity and slot sorts by its uses, and those uses are what it requires of a
deduction passed for `D`, its principal signature. Over a rule-free `English`, `D.span(i, j, D.S)`
requires `span` to take three slots, the third an item, and `S` to take none:

```qvr
deduction signature English
    atoms S, span

export define is_sentence(module D : Deduction extends English, item : D.Item) : Bool !{} =
    case item
        D.span(i, j, D.S) =>
            return true
        _ =>
            return false
```

A slot of an open atom is an item where a use puts a value of type `D.Item` there, `Int` where it
puts a value of type `Int`, and otherwise an open class that generic code passes on unchanged. Uses
fix only an open atom's slots: an open class of an atom `S`'s rules apply keeps the sort each
extension gives it, so generic code passes a value of that slot on but cannot put an item or an
`Int` there (`module-abstraction`). A value has the type
its declarations give it: a parameter's or binder's annotation, a callee's declared result type,
the declared type of a constructor's field at the type arguments of the value it matches, or the
type a callee's parameter expects. With `std.data` imported as `Data`, the pattern
`(Data.Some(i), Data.Some(j))` over two `Data.Option[D.Item]` results binds two items, so
`D.Fwd(i, j)` requires `Fwd` to take two items.
One variable filling two slots puts them in one class, so
`D.span(i, j, x) => D.span(j, i, x)` requires `span`'s first two slots to take one sort. A
requirement of a generic computation that another passes `D` on to is one of the caller too. The
requirements are part of the computation's interface: [`qvr doc`](execution-and-tooling.md) lists them after
its declaring line, as `requires D.span(a, b, D.Item)` and `requires D.S`, and the interface's
digest covers them, so changing what generic code requires changes its identity. Generic code
applying one open atom to two numbers of arguments, or using one slot as an `Int` and as an item,
is refused at the second use (`module-abstraction`); a deduction giving a required atom another
arity or other slot sorts is refused at the application, with the use that fixed the requirement
(`signature-mismatch`). An open atom generic code never names is left to the wildcard over the
extension's constructors and matches whatever arity a deduction gives it.

### Folding with a signature's cases

A signature `S` that derives `Fold` gives every deduction `D` extending it a second fold,
`D.Item.fold.S`, whose cases are the constructors `S` fixes:

<!-- compile: qiec -->
```qvr
import std.semiring

object Domain : FinSet 1

deduction signature Trees deriving (Fold)
    atoms leaf
    constructor fork : Item, Item -> Item
    rule split : fork(X, leaf) |- X

deduction Marked[W = std.semiring.Boolean] : Domain -> Domain
    extends Trees
    constructor mark : Item -> Item
    rule unmark : mark(X) |- X

define leaves(module D : Deduction extends Trees, tree : D.Item) : Int !{} =
    D.Item.fold.Trees[Int](one, sum, none, tree)
where
    define one(u : Unit) : Int !{} =
        return 1
    define sum(left : Int, right : Int) : Int !{} =
        return left + right
    define none(item : D.Item) : Int !{} =
        return 0

test "an extension's items reach the last case" =
    expect leaves(Marked, Marked.fork(Marked.leaf, Marked.fork(Marked.leaf, Marked.leaf))) == 3
    expect leaves(Marked, Marked.fork(Marked.leaf, Marked.mark(Marked.leaf))) == 1
```

`D.Item.fold.S[R](cases.., other, x)` takes a function for each constructor whose every slot `S`
fixes, in the order of `S`'s item family, then `other`, then the item. An item slot arrives folded,
at every depth, and a slot of data arrives as it is. Every other item goes to `other` whole: one an
extension's constructor builds, such as `Marked.mark(Marked.leaf)` inside a `fork` above, and one
built by an atom whose slots `S` leaves open, as it does those of an atom its rules never write. The type names `S` and the items of `D` alone, so it
is the same at a parameter and at each deduction, and the fold agrees with `N.Item.fold` at a
deduction `N` when the further cases of that fold return `other` of the item they were built from.

The fold has the case `other` because a bound is open: it admits every deduction that extends `S`,
with whatever constructors that deduction adds. No bound admits only the deductions that add none,
so `other` cannot be left out, even where every deduction at hand would never reach it.

`S` is written by its own name, without a path. If two signatures a deduction extends have one
name, the fold of that name is refused. A refused case is reported with the constructor it is for.

### What every deduction provides

A bound states, besides the item family and the core's constructors, the members every deduction
generates for the programs that query it, as
[`DEDUCTION_INTERFACE`][quivers.dsl.deduction_interface.DEDUCTION_INTERFACE] lists them. The
deduction's weights are a model of `std.semiring`'s theory `Semiring`, so the bound names their
carrier by that theory's sort, `D.W`, and their operations by its operations:

| Member | Type | Part |
| --- | --- | --- |
| `D.W` | the weight sort | weights |
| `D.W.zero`, `D.W.one` | `() -> D.W` | weights |
| `D.W.plus`, `D.W.times` | `(D.W, D.W) -> D.W` | weights |
| `D.WeightedItems`, `D.weighted_nil`, `D.weighted_cons(D.Item, D.W, D.WeightedItems)` | the weighted fact list | facts |
| `D.goals`, `D.closure` | `(D.WeightedItems) -> D.WeightedItems` | facts |
| `D.WeightedItems.fold[R]` | `(Unit -> R, D.Item * D.W * R -> R, D.WeightedItems) -> R` | facts |
| `D.Certificate`, `D.CertificatePath`, `D.SearchOrder`, `D.WitnessResult`, `D.StructuralSubstitution`, `D.StructuralPosition` and their constructors | the [finite witnesses](#finite-boolean-witnesses) | witness |
| `D.Certificate.search` | `(D.WeightedItems, D.Item, Int, Int, D.SearchOrder) -> D.WitnessResult` | witness |
| `D.Certificate.check` | `(D.WeightedItems, D.Item, D.Certificate) -> D.WitnessResult` | witness |

Every computation is pure. `D.WeightedItems.fold` is the fold
[`deriving (Fold)`](meta-and-deriving.md#deriving) gives a declared list: it takes the carrier `R`
as a static argument and one function per constructor of the list, `Unit -> R` for
`weighted_nil` and `D.Item * D.W * R -> R` for `weighted_cons`, whose third component is the fold
of the tail. Without a bracket, `D.W` is abstract: generic code holds weights
as values it can only pass on and combine with `D.W.zero`, `D.W.one`, `D.W.plus` and
`D.W.times`, and every deduction that runs in a semiring instance matches, whatever the instance.
The bracket `[W = I]`, which a deduction's header also takes, fixes the instance: `D.W` is then
`I`'s carrier, `Bool` for `std.semiring.Boolean`, and only a deduction whose semiring has `I`'s
algebra on `I`'s carrier matches. As in the header, the bracket's label names nothing, so
`[S = I]` reads alike. The witness part belongs to a deduction whose algebra is Boolean, so only a
bound whose bracket fixes such an instance states it; under any other bound, naming
`D.Certificate` or a member below it is refused with that reason and the bound to write
(`name-unknown`). The bound states `D.Certificate` abstract: its constructors are each deduction's
own, and an extension's differ from the core's (a deduction with [structural laws](#structural-laws)
adds conversion fields to every rule node). Generic code therefore names none of them; building or
matching `D.Certificate.rule.r` or `D.Certificate.fact` there is refused (`module-abstraction`).
It holds a certificate as a value, receives one from `D.WitnessResult.Proved`, and passes it to
`D.Certificate.check`. One proof search stated over a core then runs on every Boolean calculus that
extends it:

<!-- compile: standalone -->
```qvr
import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a
    rule finish : need(a) |- done(a)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

deduction C[W = std.semiring.Counting] : Domain -> Domain
    extends Steps
    rule twice : need(a) |- done(a)

define two(module D : Deduction extends Steps) : D.W !{} =
    let o <- D.W.one()
    D.W.plus(o, o)

define proved(module D : Deduction[W = std.semiring.Boolean] extends Steps) : Bool !{} =
    let facts = D.weighted_cons(D.need(D.a), true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.done(D.a), 100, 1000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "generic weights and witnesses" =
    expect two(B)
    expect two(C) == 2
    expect proved(B)
```

`two` runs in each deduction's own semiring, so `two(B)` is `true` and `two(C)` is `2`, while
`proved(C)` is refused, since `C` runs in `Counting` on `Int` (`signature-mismatch`). Generic code
passes its parameter on to code over a weaker bound; passing a parameter bounded without a bracket
to code whose bracket fixes an instance is refused. A deduction generic over a semiring theory,
`deduction G[W : T]`, runs in no instance and matches no bound, and a bound's bracket takes an
instance, not a theory: `Deduction[W : T] extends S` is refused (`signature-item`).

The queries a bound states are those of a deduction that reads its facts alone, with fixed
weights. A deduction with a lexicon matches, but its queries take the tokens first, so generic code
calling one on it is refused at that deduction (`signature-mismatch`); a deduction with learned
weights matches, but its queries carry its `Param` effect, which the pure row of the generic code
refuses. An atom of `S` follows the rule for names below a deduction
([Names below a deduction](#names-below-a-deduction)): one named as a family, `W` or `Certificate`,
is the atom where a value is read, and the family with every member below it stays stated; one
named as a provided value, `closure` or `weighted_nil`, is refused where `S` declares it.

### Names below a deduction

A deduction's vocabulary (its atoms, binders and item constructors, declared or applied by its
rules) and the members a program names share the names below it, in three namespaces, as
[`PROGRAM_MEMBERS`][quivers.dsl.deduction_interface.PROGRAM_MEMBERS] lists them:

| Namespace | Members a program names | Beside a vocabulary symbol of the same name |
| --- | --- | --- |
| types | `Item`, `W`, `WeightedItems`, `Certificate`, `CertificatePath`, `SearchOrder`, `WitnessResult`, `StructuralPosition`, `StructuralSubstitution`, `SpanProof`, `Term`, `Outcomes`, `Proofs`, `BooleanOutcomes` | both stand: `D.Certificate` is the atom where a value is read, the family in a type, and `D.Certificate.search` and `D.WeightedItems.fold` are read through their families |
| handlers | `search`, `collect`, `settle` | both stand: a handler is named only after `with` |
| values | `closure`, `goals`, `run`, `show`, `weighted_nil`, `weighted_cons`, and the row constructors `outcome_end`, `outcome_entry`, `proof_end`, `proof_entry`, `boolean_outcome_end`, `boolean_outcome_entry` | refused where the symbol is declared or applied |

Every other family, constructor and computation a deduction generates is a helper of its search,
its chart or its equality, such as the search, the goal test and the structural equality
that `==` calls. A helper is named `D.$goal`, with a member that begins with `$`, which no
identifier holds, so no source can refer to a helper and a vocabulary symbol of any other name is only
that symbol: an atom `goal`, `derive`, `eq` or `Chain` is the atom, and the search, the check, the
chart and `==` work as they do without it. A diagnostic that concerns a helper names it as "the
generated `derive` of `D`" ([`deduction_member_name`][quivers.dsl.deduction_interface.deduction_member_name]
decides every generated name). The effects, instances and handlers a deduction generates for its
queries, such as `D.query_linear_goal`, keep their open names, since a runtime configuration refers by name to
a handler it serves and no vocabulary symbol enters those namespaces.

A value position reads a local binder first, then a constructor, then a computation
([`value_reading`][quivers.qiec.names.value_reading]). The same rules hold for a bound
`Deduction extends S`, whose atoms are the vocabulary.

| Refusal | Diagnostic |
| --- | --- |
| an atom named as a value a program names | ``deduction signature Steps declares 'closure', which is the name of the query `closure` a deduction provides; both are values below the deduction, so rename the symbol`` |
| a symbol a rule applies, named so | `deduction 'D' applies 'closure', which is the name of ...` |
| binding a constructor as a computation | `'goal' names a constructor, which a value reads before a computation of that name; a constructor builds a value, as in ...` |

## Reification along an extension

A signature may derive classes for its item family `S.Item`, whose constructors are `S.NP`,
`S.span`, and so on. Every deduction extending it then

- has the inclusion `CCG.include.S : S.Item -> CCG.Item`;
- derives each class the signature derives. A class derived through morphisms, a fold such as
  `Quote[Term via q]` ([deriving](meta-and-deriving.md)), is the copair of the deduction's own
  `via` morphisms and the signature's, each clause renamed to the deduction's constructor
  (`CCG.Fwd`); the deduction's own clause for a constructor is taken first;
- has the generated property `quote of S.Item is natural along its inclusion into CCG.Item`,
  which states that the deduction's fold of an included core item is the core's fold of it,
  compared by the target's `eq`; `qvr test` runs it as a test of the module declaring the
  deduction. A signature of an imported module is named by its module path, as in
  `quote of std.grammar.ccg.Categorial.Item is natural along its inclusion into G.Item`, and
  never by the sort instantiation below, which the deduction identifies.

A refusal reports the file and line of the declaration it concerns: a signature's own fold is
refused where the signature derives it, even when an importing module triggered it, and a
deduction's fold where the deduction is declared.

Constructors are identified by origin, as composition identifies them, so a clause may name one
through any part that reaches it: the signature declaring it, any included signature extending
that one, or the signature or deduction whose fold the clause belongs to. With

```qvr
family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category, Category -> Category
    constructor Under : Category, Category -> Category

meta define reified_quote : Morph !{} =
    let s = MorphClause("Categorial.S", ValueCall("Atom", SeqCons(ValueString("S"), SeqNil)))
    let fwd = MorphClause("Reified.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let bwd = MorphClause("Reified.Bwd", ValueCall("Under", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("Categorial.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))))

deduction signature Categorial
    atoms S, Fwd, Bwd, span

deduction signature Reified deriving (Quote[Category via reified_quote])
    extends Categorial

object Word : FinSet 4

meta define words_quote : Morph !{} =
    let np = MorphClause("G.NP", ValueCall("Atom", SeqCons(ValueString("NP"), SeqNil)))
    let kim = MorphClause("G.kim", ValueCall("Atom", SeqCons(ValueString("kim"), SeqNil)))
    let sleeps = MorphClause("G.sleeps", ValueCall("Atom", SeqCons(ValueString("sleeps"), SeqNil)))
    return Morph(SeqCons(np, SeqCons(kim, SeqCons(sleeps, SeqNil))))

deduction G : Word -> Word [start=S, depth=3] deriving (Quote[Category via words_quote])
    extends Reified
    atoms NP, kim, sleeps
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps
```

`reified_quote` names `S` and `span` through `Categorial` and the slashes through `Reified`; each
spelling is the one constructor, and `G`, like any deduction extending `Reified` directly or
through a signature that extends it, inherits every clause. A lexicon's atoms are reached through their
lexicon module (`Nominals.dog`).

A constructor no part gives a clause for is refused, naming it and the declaration that
introduces it: `the fold Quote[Category] over CCG.Item has no algebra for constructor CCG.dog,
which lexicon module Nominals introduces`. There is no default clause.

Binders take part like any other constructor. A term's bound variables are items
`S.bound(k)`, with `k` the variable's [de Bruijn index](https://en.wikipedia.org/wiki/De_Bruijn_index),
the number of binders between an occurrence and its own, so alpha-equivalent terms are one item and
a binder's first slot holds `S.bound(0)`. `S.Item` then has the binders `S` declares and
`S.bound`; the inclusion keeps every number and so preserves binding; a fold's clause for a
binder receives the abstraction, the bound variable (`arg0`, folded by the clause for `S.bound`)
and the body (`arg1`); and the naturality law is checked over binding items as over first-order
ones. A deduction that declares binders has `bound` among its constructors whether or not an
entry uses one, so every extension of one signature has the same constructors.

A fold's clauses read each slot at one type, so the item family is instantiated once for each
sort assignment the extensions give `S`'s open slots. A slot is open when `S`'s rules leave its
sort to the extension, and every slot of an atom `S`'s rules never apply is open, its arity
included. A signature with nothing open has the one family `S.Item`. Otherwise each assignment
has its own family `S.at_<sorts>.Item`: the sorts of the open classes in order, then each atom
`S`'s rules never apply with the sorts of its slots. `CCGCore.at_int.Item` is the family for
lexicalized extensions, whose `span` positions are `Int`, and `CCGCore.at_item.Item` for
extensions taking their axioms as input; a `Categorial` with no rules is instantiated at
`Categorial.at_Fwd_item_item_Bwd_item_item_span_int_int_item.Item` by a lexicalized extension.
Each has its constructors (`CCGCore.at_int.span`) and the classes `S` derives; each extension
includes its own instantiation and states its law along it, and extensions with one assignment
share one family. A clause still refers to a core constructor through a part (`CCGCore.span`),
whatever the instantiation.

A signature with [declared sorts](#sorts-of-terms) has a family, an inclusion and a law for each:
`S.Mode` beside `S.Item`, `G.include.S.Mode` beside `G.include.S`, and the property that
`G.Mode.quote` restricts to `S.Mode.quote`. A deduction takes the target of each sort from the
signatures it extends, so it states its own `Quote` when it has a sort none of them gives a target. Two
signatures that give one sort different targets are refused.

## Classifying an extension

[`classify_extensions`][quivers.dsl.deduction_conservativity.classify_extensions] classifies each
deduction's extension of each signature it extends as `definitional` (it adds no rules and no
symbols), `conservative` (from any axioms in the signature's language it derives no item of that
language the signature's rules do not), `neither` (with a witness sentence and item), or
`undetermined`. `qvr check` reports every extension that is neither definitional nor
conservative as a note with code `deduction-extension`: a result of generic code over the
signature holds for the signature only. Composition is not conservative over application: on
`Mary saw` it derives `S/NP`, which application alone does not.

A guarded rule inherited through a signature uses the guard defined in the rule's module.
When a bounded witness search compares a guarded deduction with its core,
both charts use the same checked constructor vocabulary and guard bodies.
The core chart admits only the rules inherited from the signature.

## Structural laws

A [view](theories.md#views) whose codomain is a deduction signature reads the equations of its
theory as structural laws of the items. Listing the view in an `extends` line, beside the
signature it maps into, takes the deduction modulo those laws.

<!-- compile: qiec -->
```qvr
import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Sequents
    atoms plain, fork, s, pair, goal, a, b

view plain_nlp : NLP -> Sequents
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Word : FinSet 1
deduction Exchange[W = std.semiring.Counting] : Word -> Word
    extends Sequents, plain_nlp
    rule finish : s(Z) |- goal
    rule split : s(fork(plain, X, Y)) |- pair(X, Y)
```

The view sends the theory's sort to `Item` and each operation to an item template: an
application of an item constructor in which each of the operation's variables occurs once.
Every equation of the theory, including those of the theories it includes, becomes a law
between the templates' images, here `fork(plain, x, y) = fork(plain, y, x)`. A law keeps its
name and the theory that declares it, so a deduction extending two views that reach `NL` along
different paths states each law once.

A deduction signature may name a view on its `extends` line too. The laws are then part of the
signature: every deduction that extends it, directly or through other signatures, is taken
modulo them, together with any laws it takes itself, and a view reached along several paths is
taken once. A bound `Deduction[W = I] extends Swapped` admits only deductions that extend
`Swapped`, and so carry its laws; a deduction extending `Sequents` alone is refused, and the
refusal lists each law it lacks.

<!-- compile: qiec -->
```qvr
import std.semiring

theory NLP
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Sequents
    atoms plain, fork, s, goal, a, b
    rule seed : |- s(fork(plain, a, b))
    rule finish : s(fork(plain, b, a)) |- goal

view plain_nlp : NLP -> Sequents
    Structure => Item
    fork(x, y) => fork(plain, x, y)

deduction signature Swapped
    extends Sequents, plain_nlp

object Word : FinSet 1
deduction Exchanging[W = std.semiring.Boolean] : Word -> Word
    extends Swapped
```

Under the laws, an item stands for its class, the items the laws relate to it. The chart keeps
one entry per class, and a premise matches an item once for every distinct way of matching
the item's class. In `Exchange`, `s(fork(plain, a, b))` and `s(fork(plain, b, a))` are one
entry, and `split` concludes both `pair(a, b)` and `pair(b, a)` from it. The swap and its inverse
are not derivation steps: applying a law twice to return to the same occurrence adds no
derivation and no weight. Two occurrences with equal labels, as in `fork(plain, np, np)`, still
give two matches, and two rules with the same premises and conclusion still give two
derivations. A rule that rewrites a structure with its own weight, such as
`rule swap : s(fork(plain, X, Y)) |- s(fork(plain, Y, X))`, is a derivation step and is not a law.

Each law must be a **permutative** law or a **unit law**. The two sides of a permutative law apply
the same operations and the same variables, each as often, as in exchange and associativity. A unit
law states that a binary operation applied to a constant and a variable, in either order, is the
variable. Idempotence and absorption are neither and are refused, with the law's name, its theory
and the property it lacks.

A view sends a constant to an atom of its codomain, or to an application without variables:

<!-- compile: qiec -->
```qvr
import std.semiring

theory Unital
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
        nothing : Structure
    equations
        left_unit : fork(nothing, x) = x
        right_unit : fork(x, nothing) = x

deduction signature Antecedents
    atoms plain, fork, empty, s, pair, a, b

view unital : Unital -> Antecedents
    Structure => Item
    fork(x, y) => fork(plain, x, y)
    nothing => empty

object Word : FinSet 1
deduction Splits[W = std.semiring.Counting] : Word -> Word
    extends Antecedents, unital
    rule split : s(fork(plain, X, Y)) |- pair(X, Y)
```

The chart stores an item without units, so `s(fork(plain, empty, a))` and `s(a)` are the entry
`s(a)`. A variable of a premise may stand for the unit, and each choice is a match of its own: from
`s(a)`, `split` concludes `pair(empty, a)` and `pair(a, empty)`, and from `s(fork(plain, a, b))` it
concludes `pair(a, b)` and the two pairs with `empty`. From `s(empty)` it concludes
`pair(empty, empty)` once.

The unit laws must respect the other laws: when some variables of a law are the unit and the units
are removed, the other laws must equate what is left of its sides. The check tries every choice, so
it also refuses a left unit and a right unit of one operation that are different constants. The
refusal reports the law, the choice and the two terms.

A class with more than 100,000 top decompositions (ways of writing a member
as a template applied to argument classes) stops the run with a diagnostic that reports the class and
the limit, rather than enumerating it.

Under an operation with both exchange and associativity, a class is a multiset of elements. A
premise argument that can only be one element, such as `given(X)` in
`take(X, with(given(X), R))`, is matched against each distinct element first. The rest of the
class is built only for an element it matches. Once a variable fixes the element, as `X` does
here, the match therefore costs the size of the class. When no variable fixes the element, it
costs the size of the class for each element the argument matches, and each such element is a
match of its own. A premise whose two arguments may both be several elements, such as
`with(R1, R2)`, still enumerates every split of the multiset, up to the class limit.

The laws add no derivation step, but a rule can still close a cycle through them: under exchange,
`rule swap : s(fork(plain, a, b)) |- s(fork(plain, b, a))` derives its own premise's class, and with
a right unit so does `rule drop : s(fork(plain, X, Y)) |- s(X)`, when `Y` is the unit. The
cycle check compares conclusions with premises up to the laws, so such a deduction runs in
`Boolean` or another semiring with a guaranteed fixed point and is refused in `Counting`,
`LogProb` or `Viterbi` unless it declares `tolerance`.

| Requirement | Refused otherwise |
| --- | --- |
| the codomain is a deduction signature the deduction, or the signature that lists the view, also extends | `extends plain_nlp` without `Sequents` |
| the theory is closed, with no parameters | a view from `Monoid[C]` |
| every template is linear and applies an item constructor | `fork(x, y) => fork(x, x)` |
| no two templates unify | two operations sent to overlapping applications |
| every law is permutative or a unit law | `idempotent : fork(x, x) = x` |
| the unit laws respect the other laws | `left_unit : fork(e, x) = x` with `right_unit : fork(x, d) = x` |
| no `assume` line, since the quotient establishes the view's equations | `assume exchange` |
| a guard reads only numbers and strings | `when X != Y` with `X` an item |
| a rule that derives an item equal to its premise up to the laws runs in a semiring with a fixed point | `swap` above, under exchange, in `Counting` |

The quotient establishes the view's own equations, but it does not establish those of an
interpretation of the deduction's proofs. A closed interpretation is accepted when no operation
binds a term of a sort a law rewrites and no result type depends on one; otherwise the checker
reports each unmet law with its theory. An index map is accepted when it sends the two sides of
every law to the same target term. [Finite witnesses](#finite-boolean-witnesses) record each
structural step a rule application uses, with its law, direction, substitution and position, and
the checker replays every step. A transpiler reports a capability diagnostic for a deduction
taken modulo laws. [The semantics](../../semantics/composable-deductions.md#8-structural-laws)
defines the classes and the derivations.

## Static assertions about rules

Some facts about a calculus are facts about its rules. A calculus without weakening, contraction
or expansion keeps the count of each formula, so a sequent whose counts differ has no proof, and
adding one of those rules makes this false. A `static assert` in the body of a deduction signature
states such a fact as an obligation of every deduction that extends the signature, directly or
through another. In the body of a deduction it is an obligation of that deduction. The name `rules`
in its condition is the deduction's rule set, and the condition answers `RulesHold` or
`RuleFails(name, reason)`:

```qvr
import std.semiring

object Domain : FinSet 1

meta define keeps(calculus : RuleSet) : RuleVerdict !{} =
    case calculus
        RuleSet(rules, _, _) =>
            each(rules)

#! Every variable of a rule's premises occurs in its conclusion as often as in the premises.
meta define each(rules : Seq[RuleDesc]) : RuleVerdict !{} =
    case rules
        SeqNil =>
            return RulesHold
        SeqCons(RuleDesc(name, _, telescope, premises, conclusion, _, _), rest) =>
            let kept <- same(telescope, premises, conclusion)
            if kept then
                each(rest)
            else
                return RuleFails(name, "a variable occurs in the conclusion and in the premises a different number of times")

meta define same(telescope : Seq[SynBinder], premises : Seq[RuleTerm], conclusion : RuleTerm) : Bool !{} =
    case telescope
        SeqCons(BindIndex(x, _), rest) =>
            let before <- total(x, premises)
            let after <- occurrences(x, conclusion)
            let others <- same(rest, premises, conclusion)
            return before == after && others
        _ =>
            return true

meta define total(x : String, terms : Seq[RuleTerm]) : Int !{} =
    case terms
        SeqNil =>
            return 0
        SeqCons(term, rest) =>
            let first <- occurrences(x, term)
            let others <- total(x, rest)
            return first + others

meta define occurrences(x : String, term : RuleTerm) : Int !{} =
    case term
        RuleVariable(y, _) =>
            if x == y then
                return 1
            else
                return 0
        RuleApply(_, arguments) =>
            total(x, arguments)
        _ =>
            return 0

deduction signature Resources
    atoms holds, goal
    constructor both : Item, Item -> Item
    rule pair : holds(X), holds(Y) |- holds(both(X, Y))
    static assert keeps(rules)

deduction Linear[W = std.semiring.Boolean] : Domain -> Domain
    extends Resources
    rule swap : holds(both(X, Y)) |- holds(both(Y, X))
```

With the rule `discard : holds(X), holds(Y) |- holds(X)` in place of `swap`, the check reports the
rule at its own line:

```text
linear.qvr:61:4: [qiec-rule-assert] rule 'discard' of deduction 'Linear' fails the static assertion
keeps(rules) that deduction signature 'Resources', which it extends, states: a variable occurs in
the conclusion and in the premises a different number of times
```

The rule set is that of the composed deduction: the rules of each signature it extends, the
instances of its schemata, the rules lexical expansion adds, and its own. It also holds the
[structural laws](#structural-laws) taken through views and the image of each operation, so a
predicate can test a law as it tests a rule. The families that describe it are listed with
[the meta prelude](meta-and-deriving.md#the-rules-of-a-deduction).

The condition and every meta computation it calls must be total, by the check that
[guards](#inline-rule-guards) that recurse pass, so a condition that performs an effect, a refusal
included, is refused. A signature that no deduction extends is not checked, since a property of a
rule set need not hold of a part of it. An importer that extends the signature is held to the
obligation without importing the predicate. In generic code, a parameter bounded by the signature,
`module K : Deduction[W = I] extends Resources`, takes only a deduction that satisfies it.

## Refusals

| Code | Refused |
| --- | --- |
| `qiec-structural-law` | an interpretation or index map that does not establish a structural law of the deduction it reads |
| `qiec-rule-assert` | a rule set that fails a static assertion of the deduction or of a signature it extends, or an assertion that is not total |
| `qiec-deduction` | an unknown signature or lexicon module, an atom or rule declared by two origins, an entry category using an atom its signature lacks, a lexicon for a signature the deduction does not extend, a signature rule applying an undeclared symbol, an ill-formed schema, constraint, or instance, `shared` with `parent` |
| `qiec-deriving` | a fold over an extension's items with no clause for a constructor |
| `module-abstraction` | generic code assuming the core's constructors are all there are, referring to a member derived for the bound's items such as `D.Item.fold` (the refusal lists the folds with a signature's cases the bound has) or a constructor of its certificates such as `D.Certificate.rule.r`, or using an open atom with two arities or one slot as an `Int` and as an item |
| `qiec-interpretation` | an interpretation of a parameter's certificates with no clause for a rule or law of the bound, two clauses for one, an `axiom` clause that refers to no leaf, or an operation that does not take what its rule offers |
| `module-application` | an interpretation over a module that is no deduction |
| `signature-mismatch` | a deduction that does not extend the signature, a functor's argument with a rule, law or lexicon that an interpretation in the functor has no clause for, a module for a deduction, other slot sorts, an open atom with another arity or other slot sorts than generic code's uses require, a deduction in another semiring than a bound's bracket fixes, a deduction generic over a semiring theory, a parameter bounded without a bracket passed to a bound with one, a fact query called on a deduction with a lexicon |
| `signature-item` | a bound's bracket ranging over a theory, `Deduction[W : T] extends S` |
| `name-unknown` | an extension's constructor named in generic code over the core, a witness member, or an interpretation of the certificates, under a bound that fixes no Boolean instance, a provided member an atom of the core shadows |
