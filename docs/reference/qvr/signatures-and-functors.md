# Signatures, functors, and module parameters

A *signature* lists the interface a [module](modules.md) parameter must implement.
A *functor* declares a module with such parameters, and a computation can also take a module
parameter. QVR checks the body once against the signatures, then specializes it for each use
with matching arguments [@rossberg2014fing; @elsman2018static]. The resulting flat program is
the input to the [reference machine](../../developer/qiec.md#reference-evaluator) and the
transpilers. [The semantics of functors](../../semantics/functors.md) gives the elaboration
and its soundness argument.

## Signatures

`signature S` declares a module type. A signature can state an item's kind, type, or full declaration.

| Item | States |
| --- | --- |
| `family T : Type` | an *abstract* family: matching modules choose it, generic code cannot look inside |
| `family T : FinSet` | an abstract family whose values are finitely many, so generic code may use it as an axis or a plate |
| `family T : Type = Real` | a *manifest* family: a family that equals a type |
| `define f(x : T) : U !{e}` | a computation by its type and effect row |
| `deduction G : A -> B` | a deduction by its header |
| `alphabet A` | an enumerated object whose symbols and size the matching module chooses |
| `relation R [algebra=markov]` with tapes and optional weights | a relation's algebra, ordered input and output alphabets, and weights record |
| `program p(x : T) : A -> B [effects = [Sample]] returns U` | a program by its header, the effects it may perform, and the type of its value |
| `morphism f : A -> B [role = parameter]` | a morphism by its type and the options stated |
| `module M : S` | a nested module that matches the signature `S` |
| `include S` | every item, law, and constraint of the signature `S`, or of the signature a [theory](#theories-as-signatures) states |
| any other declaration | the declaration itself, which a matching module states identically |

<!-- compile: standalone -->
```qvr
signature WorldModel
    family World : Type
    define pick(n : Int) : World !{}
    define holds(n : Int, w : World) : Bool !{}
```

A signature's items are not exported one by one: a module matches the signature when it exports
all of them. A family without constructors, a computation without a body, a deduction without
rules, or a program without a body outside a signature is refused (`signature-item`): it specifies
an item and declares nothing. In a module, `family T : Type = U` names the type `U`, and every use
of `T` reads `U`. Where a type names an object, two aliases of one type name one object, and a
parameter family such as `O.State` names one object at each application.

### Programs, morphisms, and nested modules

A `program` item states a program's static binders, value parameters, domain, and codomain, as its
header would. The module's program matches when its header is the same up to renaming of binders.
An `effects = [...]` option bounds the effects the program may perform, `effects = Pure` admits
none, and an omitted option admits any; the module's program is refused when it performs an effect
outside the bound, counting the effects of the programs and computations it calls. `returns U`
states the type of the program's value. Generic code runs the parameter's program like any other:

<!-- compile: standalone -->
```qvr
object Row : FinSet 4

object Values : Real 1

signature Drawing
    program draw(scale : Real) : Row -> Values [effects = [Sample]] returns Real

module Model : Drawing
    export program draw(scale : Real) : Row -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        return z

module Use(D : Drawing)
    export program top : Row -> Values
        let a <- D.draw(2.0)
        observe y : Row <- Normal(loc=a, scale=1.0)
        return y

module Applied = Use(Model)
```

A `morphism` item without an initializer states a morphism's type and options; the module's
morphism matches when its domain and codomain are the same and every option the item states has the
stated value. A `module M : S` item is matched by an exported nested module that matches `S`, and
generic code reaches its items as `P.M.name`. A nested module sealed by ascription keeps its
abstract families abstract.

### Inclusion

`include S` makes the items, laws, and constraints of `S` items of the including signature, so a
signature can be built from smaller ones:

<!-- compile: standalone -->
```qvr
signature Carrier
    family T : Type
    define zero() : T !{}

signature Monoid
    include Carrier
    define plus(a : T, b : T) : T !{}
```

An item reached twice through the same declaration is one item, and two included abstract families
of one name and kind are one family, so `include Carrier` and `include Unit` share `T` when each
declares it abstractly. A signature's own `family T : Type = Int`, or a family with constructors,
refines an included abstract `T`. Any other name declared twice is refused (`signature-item`), and a
signature that includes itself, directly or through others, is refused (`module-recursion`).

### Theories as signatures

A [theory](theories.md) without dependent sorts states a signature: an abstract family for each
sort, a pure computation for each operation, and a law for each equation and rule. A theory can thus
stand wherever a signature can, as the bound of a module parameter, in an ascription, and in
`include`:

<!-- compile: standalone -->
```qvr
theory Semilattice
    sorts V
    operations
        meet : V, V -> V
    equations
        idempotent : meet(x, x) = x
        commutative : meet(x, y) = meet(y, x)

signature Values
    family V : Type
    define meet(x : V, y : V) : V !{}
    define rank(x : V) : Int !{}
    include Semilattice

module And : Values
    export family V : Type = Bool
    export define meet(x : V, y : V) : V !{} =
        return x && y
    export define rank(x : V) : Int !{} =
        return 0
```

A module that matches `Values` satisfies the equations of `Semilattice`, and a violation is reported
under the theory's name for the equation, `Semilattice.idempotent`. A sort or operation of an
included theory is the signature's own family or computation of the same name, when it has one. The
two must agree: the family takes no parameters, and the computation is pure and has the operation's
type, where a family the signature defines as a type is read as that type.

When the names differ, a [view](theories.md#views) from the theory into the signature states the
same laws. Its mappings send each sort to a family of the signature or to a type its computations
use, and each operation to one of its computations or to a term over them:

<!-- compile: standalone -->
```qvr
theory Semilattice
    sorts V
    operations
        meet : V, V -> V
    equations
        commutative : meet(x, y) = meet(y, x)

signature Overlap
    family Region : Type
    define common(a : Region, b : Region) : Region !{}

view overlap : Semilattice -> Overlap
    V => Region
    meet => common
```

The image of each equation is a law of `Overlap`, reported as
`Semilattice.commutative (by view overlap)`. The view is declared in the module that declares the
signature, so every use of the signature reads the same laws, and it cannot `assume` an equation,
since each matching module is checked against all of them. A view that is not a morphism into the
signature is refused where it is declared (`signature-item`).

A [model](theories.md#models) of a theory is a module that matches the theory, and can be the
argument of a functor or of a computation with module parameters.

### Finite types

A tensor axis, a `for` and a plate each range over a finite type. Generic code ranges over a type of
its parameter when the signature states that the type is finite:

<!-- compile: standalone -->
```qvr
signature Layout
    family Row : FinSet

module Totals(L : Layout)
    export define total(y : Real[L.Row]) : Real !{} =
        return sum(y)

module Four
    export family Row : Type = Fin 4

module FourTotals = Totals(Four)
```

`family Row : FinSet` is matched by any finite type: `Fin n`, `Bool`, an enumerated object, an index
sort whose constructors take no arguments, and a record, variant or family of finite types. The
number of its values is known only at the application, as an alphabet's is, and generic code cannot
name them. A family with parameters, `family Row[n : Nat] : FinSet`, is finite at every argument. A
type with infinitely many values, such as `Real[Fin 2]`, is refused where the functor is applied
(`signature-mismatch`). A program's binder `[K : FinSet]` takes the same types, given by name.

Over `family Row : Type` the signature admits types with infinitely many values, so `Real[L.Row]`,
`for r : L.Row` and a plate over `L.Row` are refused in the body (`qiec-axis`). An alphabet is a finite
type that also enumerates its symbols: an `alphabet` item satisfies a signature that asks for a
`FinSet` family, and a `FinSet` family does not satisfy one that asks for an alphabet.

### Alphabet and relation interfaces

An `alphabet A` item matches an exported enumerated object such as `object A : {a, ab, bb}`, or
an index sort whose constructors take no arguments, such as `index A = Early | Late`.
An abstract `family T : Type` item asks for any type, so it is matched by a family, an index sort,
or an enumerated object as well. An object that is not a type of values, such as `object T : Real 3`
or `object T : FinSet 3`, is refused (`signature-mismatch`).
Its symbol type and nominal tensor axis are available when checking generic code. For instance,
`Real[A]` gives one entry per symbol and has a different type from `Real[B]` for another alphabet
`B`. The matching module determines the symbols, their order, and the size of the axis. Generic
code may build variants, records, and families over its alphabets and use them as axes;
[abstract alphabets](finite-axes.md#abstract-alphabets) gives the rules.

A relation item states its algebra and the ordered input and output tapes. An optional
`weights : {...}` line gives the exact live weights record. Omitting it specifies an empty record.
The line may instead name a family of the signature, `weights : Parameters`, which each matching
module defines as the record its relation's arcs use. Generic code then holds the weights as that
family and passes them on whole: a query takes them as a `P.Parameters`, and the expected counts of
a Markov relation are a `P.Parameters` too, since a count of a Markov weight is a real like the
weight. A relation built from such a relation by a recipe has the family as its weights when every
other operand has no weights, and is refused otherwise. A logprob relation states its weights
record, because its counts have another type than its weights.
Constant arc and boundary weights, including numeric weights read from a table, are held by the
relation. A matching module can implement the relation with authored arcs, a table, or a recipe
that has the specified interface.

Generic queries can read a string of space-separated symbols using `R.tapeK_split`. To use
`R.tapeK` with raw text, specify `alphabet A [decoding=unique]`. Matching checks that any one
spelling has at most one sequence of symbols. For instance, `{a, ab, bb}` passes and reads
`abb` as `a bb`. The alphabet `{a, aa}` is refused at the match because `aa` can spell
`aa` or `a a`.

<!-- compile: standalone -->
```qvr
signature Study
    alphabet Gamma [decoding=unique]
    alphabet Sigma
    relation spelling [algebra=markov]
        input Gamma
        output Sigma
        weights : {entry : Real}

module Reader(Data : Study)
    export define mass(text : String, entry : Real) : Real !{} =
        let lim = {states = 100, work = 1000, closure = 100}
        Data.spelling.weight(Data.spelling.tape0(text), Data.spelling.any1, {entry = entry}, lim)

module English
    export object Gamma : {sh, x}
    export object Sigma : {s}
    export relation spelling [algebra=markov, states=2]
        input Gamma
        output Sigma
        initial 0 [weight=1.0]
        arc 0 -> 1 [labels=(sh, s), weight=entry]
        final 1 [weight=1.0]

module Linked = Reader(English)

export define spelling_mass(text : String, entry : Real) : Real !{} =
    Linked.mass(text, entry)
```

<!-- compile: standalone -->
```qvr
signature Coin
    alphabet Toss
    alphabet Side
    family Parameters : Type
    relation flip [algebra=markov]
        input Toss
        output Side
        weights : Parameters

module Reader(Data : Coin)
    export define mass(text : String, w : Data.Parameters) : Real !{} =
        let lim = {states = 100, work = 1000, closure = 100}
        Data.flip.weight(Data.flip.any0, Data.flip.tape1_split(text), w, lim)

module Fair
    export family Parameters : Type = {heads : Real, tails : Real}
    export object Toss : {toss}
    export object Side : {up, down}
    export relation flip [algebra=markov]
        input Toss
        output Side
        state s
        initial s [weight=1.0]
        arc s -> s [labels=(toss, up), weight=heads]
        arc s -> s [labels=(toss, down), weight=tails]
        final s [weight=1.0]

module Flipped = Reader(Fair)

export define flips(text : String) : Real !{} =
    Flipped.mass(text, {heads = 0.5, tails = 0.5})
```

A relation declared in generic code can bind schema variables over an abstract alphabet. QVR
checks the arc labels and indexed weights in terms of the variables' domains, then expands
the states and arcs with the matching module's symbols. A weight indexed by a schema keeps its
declared axes when a guard leaves no arcs, in which case its expected counts are zero.
A query for the expected count of each individual arc requires a concrete primitive relation.

The same signature can be used with a [module hole](linking-and-sites.md). See the relation
reference for [tapes, weights, and queries](relation-declarations.qvr.md).

### Laws

An `equations` block states laws over the signature's computations. A law
`name : lhs = rhs` relates two value expressions, read as the sides of an
[`expect`](testing.md) are, and holds at every assignment of its variables. It may apply the
computations of the signature and of its nested modules (`Base.rate`), the constructors and
computations in scope, and the built-in functions, and it may calculate, compare and read
literals. A computation is applied by a call, so one without parameters is written `unit()`. A
name that is no declaration in scope is a variable of the law; its type is that of the
parameters it fills. A computation's bare name is refused where it stands for a value, and refers to
the function where a parameter takes one.

Either side may contain the constants `true` and `false`, the connectives `not`, `&&` and `||`,
or a conditional `select(condition, x, y)`. For instance, `before(s, t) || before(t, s) = true`
requires every pair of times to be comparable.

Two clauses may follow the sides, in this order:

- `when guard` restricts the law to the assignments at which the guard, a truth value, is true.
- `within tolerance` states that the sides are close: corresponding numbers differ by at most the
  tolerance, a number that is not negative, in absolute value, and everything else in the two
  values is equal, as in `expect a == b within t`. The sides are then evaluated in `float64`. The
  tolerance may mention the law's variables.

<!-- compile: standalone -->
```qvr
signature Clock
    family Time : Type
    define before(s : Time, t : Time) : Bool !{}
    define size(t : Time) : Real !{}
    equations
        transitive : before(r, t) = true when before(r, s) && before(s, t)
        inverse : exp(size(x)) * exp(-size(x)) = 1.0 within 1.0e-9
```

A law with a guard or a tolerance is not the equality of its sides, and is never used as one. The
laws that are equations between applications of the signature's computations form the
signature's theory. A computation's parameter or result whose type applies one of the signature's
families has that family's sort (a family the signature defines as a type has the sort of that type), and any other type, such as `Bool` or `Real[Fin 2]`, is a sort
of its own, named by its head; a computation's static binders are not written in a law's terms.
Every module that matches the signature is checked against its laws once the program is compiled,
by `load`, `loads`, `qvr check`, `qvr test`, and
[`check_signature_laws`][quivers.dsl.check_signature_laws] alike, so a module that breaks a law
runs none of its tests.

A law whose every carrier is a closed finite type, `Bool`, `Unit`, or a data family of the
module, reached through the signature's families or through the other types its computations
take, and whose operations take no static binders, is checked at every assignment of those
carriers. This decides the law. A law that fails is refused with the assignment and both sides'
values (`signature-mismatch`).

Any other law, one within a tolerance, over `Int`, real numbers, tensors or records of them, over a sort that stands for
more than one type, or over computations generic in static binders, is tested at the module.
The law is typed there: each of its applications is the computation that realizes the operation,
its static binders are solved from the types of its arguments and of the place it fills, and each
variable takes the type of the parameters it fills. A `Nat` binder that nothing solves is
instantiated at 1, 2 and 3, so the law is tested at every combination of sizes of its free
binders. Each variable then ranges over the values a [`property`](testing.md#properties) variable
of its type ranges over: every assignment when all are finite and there are at most 10,000, and
otherwise 100 assignments drawn from seed 0 with sizes growing to 20, divided over the
instantiations (at least 10 each). An assignment the guard excludes is drawn again, and a law
whose guard admits none of ten times as many is refused. Both sides run in exact numbers and are
compared exactly, unless the law has a tolerance. That a law held at these assignments is
evidence for it and no proof. A failing assignment is shrunk, and the module is refused with the
instantiation, the assignment and both sides' values. [`check_signature_laws`][quivers.dsl.check_signature_laws] reports each
law as `checked` or `tested`, with the cases, the seed, the instantiations and the tolerance, and `qvr test`
prints the same before the module's tests.

A law that can be neither checked nor tested is refused at the match with the reason: a variable
that stands for two types at the module, a free static binder that is not a `Nat`, sides of two
types, a variable whose type has no generated values (a function type, an opaque family without
`F__arbitrary`), an operation that performs effects, or a side with no exact value, such as one
that runs `exp` or a floating-point tensor kernel, in a law without a tolerance. Such a law is
stated `within` one, or written instead as a
[`property`](testing.md#properties) over the module's computations, which `qvr test` runs at the
values and in the numbers it declares, and, for a computation with static binders, at the
instances the property names.

Generic code may pass a module parameter where a signature with laws is required, to a functor
its body applies or to a computation it calls. A parameter has no values to test a law on, and it
is known to satisfy the laws its own signature states and no others. Each law owed must follow from
one of them by its form: the same sides, read through the match up to the names of the variables
and the direction, under the same guard or none, and at least as close. An equality thus gives the
same law `within` any literal tolerance, and a tolerance gives any larger one, while a law `within`
a tolerance never gives the equality. Otherwise the use is refused in the generic code, whether or
not that code is ever applied (`signature-mismatch`). The same holds for a module item of a parameter, a hole, and a sealing of
generic code, each known by its signature alone. The laws are checked on each concrete argument
where it is matched. Other generic modules, a functor's body or an application at a parameter, owe
their laws at each application, where the module they stand for is concrete.

<!-- compile: standalone -->
```qvr
signature Monoid
    family T : Type
    define unit() : T !{}
    define plus(x : T, y : T) : T !{}
    equations
        left_unit : plus(unit(), x) = x
        right_unit : plus(x, unit()) = x

family Parity : Type
    constructor Even : Parity
    constructor Odd : Parity

module Xor : Monoid
    export family T : Type = Parity
    export define unit() : Parity !{} =
        return Even
    export define plus(x : Parity, y : Parity) : Parity !{} =
        case x motive => Parity
            Even =>
                return y
            Odd =>
                case y motive => Parity
                    Even =>
                        return Odd
                    Odd =>
                        return Even

module Sum
    export define unit() : Int !{} =
        return 0
    export define plus(x : Int, y : Int) : Int !{} =
        return x + y

property "zero is a left unit of the sum" forall (x : Int) =
    expect Sum.plus(Sum.unit(), x) == x

property "zero is a right unit of the sum" forall (x : Int) =
    expect Sum.plus(x, Sum.unit()) == x
```

Loading checks `Xor` against both laws at every assignment of the two values of `Parity`. The sum
of integers is not ascribed `Monoid`, since its laws range over every `Int`; its two laws are
stated as properties, which `qvr test` runs on generated integers.

## Structures and ascription

`module M` with an indented body declares a module inside a module: its declarations are private
unless exported, exactly as a file's are, and they are reached as `M.name`. `module M : S`
ascribes a signature *transparently*: the module must match `S`, it exports only the items of `S`,
and its families stay what they are. `module M :> S` *seals* it: the families `S` leaves abstract
become abstract outside the module.

<!-- compile: standalone -->
```qvr
signature WorldModel
    family World : Type
    define pick(n : Int) : World !{}
    define holds(n : Int, w : World) : Bool !{}

module Boolean : WorldModel
    export family World : Type
        constructor Here : World
        constructor There : World
    export define pick(n : Int) : World !{} =
        if n > 0 then
            return Here
        else
            return There
    export define holds(n : Int, w : World) : Bool !{} =
        case w motive => Bool
            Here =>
                return n > 2
            There =>
                return false

module Sealed = Boolean :> WorldModel

define judge(n : Int) : Bool !{} =
    let w <- Sealed.pick(n)
    Sealed.holds(n, w)
```

`judge` passes a world from `Sealed.pick` to `Sealed.holds` without knowing what a world is. Writing
`Sealed.holds(n, Boolean.Here)` instead is refused (`module-abstraction`): `Sealed.World` is
abstract, so `Boolean.World` is not one.

A module matches a signature when it exports every item with the specified kind and:

* an abstract family with the specified parameters and indices;
* a family equal to a type with exactly that type;
* a computation at a type the specified one can call it at, with no effect the specification
  does not allow (checked by generated code that calls it at the specified type);
* a manifest item with the same declaration (the same constructors, operations, or definition);
* a deduction with the same header,
* an alphabet that meets any stated decoding requirement,
* a relation with the specified algebra, ordered tape alphabets, and live weights record.

A mismatch is refused with the missing or mismatched item named (`signature-mismatch`):

```text
main.qvr:28:13: error[signature-mismatch]: module Partial does not match signature WorldModel: it exports no computation 'holds'
main.qvr:31:13: error[signature-mismatch]: module Wrong does not match signature WorldModel: computation 'holds' does not have the specified type and effect row: [qiec-call] call to 'Wrong.holds' argument 0: expected Real, got Int
```

## Functors

A module with parameters is a functor. Each parameter is named and has a signature; inside the
body, `W.holds` and `W.World` name the parameter's items, and nothing else about the argument is
known. `F(A, B)` applies a functor, and `module M = E` names a module expression: a path, an
application, or a sealing `E :> S`.

<!-- compile: standalone -->
```qvr
family Sentence : Type
    constructor Fact : Int -> Sentence
    constructor Not : Sentence -> Sentence

signature WorldModel
    define holds(n : Int) : Bool !{}

module Discourse(W : WorldModel)
    export define truth(s : Sentence) : Bool !{} =
        case s motive => Bool
            Fact(n) =>
                W.holds(n)
            Not(p) =>
                let b <- truth(p)
                return not b

module Parity : WorldModel
    export define holds(n : Int) : Bool !{} =
        let half = n / 2
        return 2 * half == n

module Experiment = Discourse(Parity)

define rate(n : Int) : Bool !{} =
    Experiment.truth(Not(Fact(n)))
```

The body is checked once at the signatures of its parameters, whether or not the functor is ever
applied, so a body that relies on more than its parameters' signatures is refused at the functor.
A result signature written after the parameters, `module F(A : S) : R` or `:> R`, is part of the
functor: the body is matched against `R` there, at the parameters' signatures, so a body that
matches `R` only for some arguments is refused at the ascription (`signature-mismatch`), and an
application never refuses what that match accepts.
Each argument must match its parameter's signature, with the item and the parameter named when it
does not. A functor cannot be named into before it is applied (`module-application`).
A module's or a signature's name names nothing else in its scope: a record, a family or any other
declaration of the same name beside it is refused at the later of the two
(`module-alias-clash`).

### Sharing

`S with family T = U` refines a signature: its abstract family `T` must be `U`. A functor states
that two parameters share a family this way:

```qvr
signature Grammar
    family Entity : Type
    define subject() : Entity !{}

signature WorldModel
    family Entity : Type
    define holds(e : Entity) : Bool !{}

module Discourse(G : Grammar, W : WorldModel with family Entity = G.Entity)
    export define subject_holds() : Bool !{} =
        let e <- G.subject()
        W.holds(e)
```

An argument for `W` whose `Entity` is not the grammar's is refused (`sharing-mismatch`), with the
constraint and what the family is instead. Inside the body, `W.Entity` and `G.Entity` are one type.

`S with alphabet A = P` shares an alphabet the same way: its alphabet item `A` must be the alphabet
the path `P` names, an alphabet item of another parameter or an alphabet a module declares. Two
alphabets are one only when they are one declaration, and an object declared as another object
(`object Input : Symbols.Input`) is that object's declaration. A join of one parameter's relation
with another's is then well typed in the functor's own check:

```qvr
import std.strings as S

signature Kernel
    alphabet Input
    alphabet Response
    relation answer [algebra=markov]
        input Input
        output Response
        weights : {miss : Real, hit : Real}

signature Task
    alphabet Input
    alphabet Response
    relation task [algebra=markov]
        input Response
        output Input

module Run(K : Kernel, T : Task with alphabet Input = K.Input with alphabet Response = K.Response)
    relation run = join(K.answer, T.task, 0, 1, keep_shared=true)

    export define probability(record : String, w : run.Weights) : Real !{} =
        let lim <- S.limits()
        run.weight(run.any0, run.tape1_split(record), run.tape2_split(record), w, lim)

module Symbols
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}

module Attempts : Kernel
    export object Input : Symbols.Input
    export object Response : Symbols.Response
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, failure), weight=miss]
        arc ready -> ready [labels=(offer, success), weight=hit]
        arc ready -> ready [labels=(idle, nothing), weight=1.0]
        final ready [weight=1.0]

module UntilSuccess : Task
    export object Input : Symbols.Input
    export object Response : Symbols.Response
    export relation task [algebra=markov]
        input Response
        output Input
        state open, closed
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        arc open -> closed [labels=(success, offer), weight=1.0]
        arc closed -> closed [labels=(nothing, idle), weight=1.0]
        final open [weight=1.0]
        final closed [weight=1.0]

module Played = Run(Attempts, UntilSuccess)

export define first_failure() : Real !{} =
    Played.probability("failure success nothing", {miss = 0.5, hit = 0.5})
```

An argument whose `Input` is another declaration is refused at the application
(`sharing-mismatch`), with the alphabet the constraint requires and the argument's own. The two
forms mix in one list, `T : Task with alphabet Input = K.Input with family Score = K.Score`, and
each refers to an item of its own kind: `with family` an abstract family, `with alphabet` an alphabet
(`signature-item` otherwise, with the kind the item has). The right side of `with alphabet` is a
path, never a type expression.

A deduction bound shares its weights the same way. `Deduction extends S` admits every deduction
extending the deduction signature `S`, and states, besides its items, the members every deduction
provides, over a weight sort `D.W` it holds abstract. `Deduction[W = I] extends S`, in the bracket
a deduction's header takes, constrains `D.W` to be the carrier of the semiring instance `I` and
admits only deductions that run in `I`'s algebra on that carrier; a Boolean instance also gives
the finite witnesses. Both bounds type a computation's module parameter and a functor's ([what every
deduction provides](composable-deductions.md#what-every-deduction-provides)).

### Functors over deductions

A functor whose parameter has a deduction bound is applied to a deduction as to a module, and the
rule that admits a deduction for a computation's module parameter admits it here:

<!-- compile: qiec -->
```qvr
import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms start, done
    rule finish : start |- done

deduction Direct[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps

signature Prover
    family Goal : Type
    define proves(goal : Goal) : Bool !{}

module Proves(K : Deduction[W = std.semiring.Boolean] extends Steps) : Prover
    export family Goal : Type = K.Item

    export define proves(goal : Goal) : Bool !{} =
        let facts = K.weighted_cons(K.start, true, K.weighted_nil)
        let result <- K.Certificate.search(facts, goal, 10, 100, K.SearchOrder.Earliest)
        case result
            K.WitnessResult.Proved(_) =>
                return true
            _ =>
                return false

module P = Proves(Direct)
```

The body is checked once at the bound, and an application that the bound does not admit is refused
where it is written (`signature-mismatch`). A functor may pass its parameter on to another functor
or to a computation with a module parameter, and may
[interpret its certificates](composable-deductions.md#interpreting-the-certificates-of-a-parameter).
A deduction is an argument and not a module: `module X = Direct` is refused (`module-application`).

### Applicative and generative functors

Whether two applications of a functor to the same arguments are the same module depends on the
functor's effects. A functor whose instantiation allocates nothing is *applicative*: an application
is identified by the functor and its arguments, so `Wrap(Ints).Item` is one type however often it
is written, and its declarations exist once. A functor that allocates learnable parameters or
sample sites is *generative*: each application is a module of its own, with its own declarations,
its own parameters, and its own abstract types. A declaration allocates when it is a computation
whose effect row holds an instance of `Random` or `Param`, a program, or a declaration that owns
learnable parameters (a morphism that is neither `observed` nor `let`, a deduction with learnable
weights or latent lexical categories, an encoder, a decoder).

## Flat names

Static interpretation names each declaration by the module it belongs to. A module declared in a
module extends its parent's path (`main.Boolean:World`); an application names its functor and
arguments (`main.Discourse(main.Parity):truth`), followed by `#` and the application's site for
a generative functor (`main.Prior(main.Ints)#main.G1:draw`). A site is the binding when the
application or sealing is the binding's whole module expression, and the binding followed by `/`
and an index from 1 for each one written inside it, outermost first (`module Q = F(M :> S)` seals
at `main.Q/1`). An application written as a call's module argument has no binding, so its site is
the module it is written in followed by `/` and the application's line and column
(`main.Recorded(main.Exp)#main/35:19`). A module declared in a generative application or a sealing extends the
parenthesized parent, `((main.M:>main.S)#main.P).Inner:T`. The checking program names an abstract family `F#W:World` for a functor parameter
and `(M:>S)#site:World` for a sealed module, and a diagnostic spells it as source does: `W.World`,
`P.World` for `module P = M :> S` (`P.Inner.T` for a module item of it), and `(M :> S).World` for a sealing inside a larger expression.

## Module parameters of computations

A computation can take modules as parameters. `module R : S` among its parameters binds a module
that each call passes, and `R.Item`, `R.label` name its items:

<!-- compile: standalone -->
```qvr
signature Reader
    family Item : Type
    define label(i : Item) : Int !{}

module Numbers
    export family Item : Type
        constructor Num : Int -> Item
    export define label(i : Item) : Int !{} =
        case i motive => Int
            Num(n) =>
                return n

module Doubles
    export family Item : Type
        constructor Twice : Int -> Item
    export define label(i : Item) : Int !{} =
        case i motive => Int
            Twice(n) =>
                return n + n

define describe(module R : Reader, i : R.Item) : Int !{} =
    let n <- R.label(i)
    return n + 1

define main(n : Int) : Int !{} =
    let a <- describe(Numbers, Numbers.Num(n))
    let b <- describe(Doubles, Doubles.Twice(n))
    return a + b
```

`describe` is checked once at `Reader`, and each call is a call of its specialization at the module
passed (`main.describe(main.Numbers):describe`), so no compiled computation takes a module. A call
at the same module reuses one specialization. The call may be a function value's body, as in
`traverse(xs, x -> scale[n](R, x))`, with static arguments, and the module it passes on is matched
there in the same way. A module argument is a module's name or a functor applied to module
arguments, `run(Recorded(L), ...)` or
`run(Recorded(Passed(L)), ...)`. Generic code may apply a functor to its own module parameter
there, as `module M = Recorded(L)` would apply it; the application is matched against the
parameter's signature where it is written, and an applicative functor's application at the same
arguments is one module, so two calls at it share one specialization. A value where a module
parameter expects a module, or a module anywhere else, is refused (`module-application`).

### Implicit module parameters

`{module M : S}` binds a module that calls leave out. It is filled by the *implicit module* in scope
that solves the requirement: the signature, with its sharing constraints read at the call's static
arguments. `implicit module I : S ...` declares one, and an implicit functor solves a requirement
through its own parameters, which are resolved in turn.

<!-- compile: standalone -->
```qvr
signature Eq
    family T : Type
    define eq(x : T, y : T) : Bool !{}

family Box[A : Type] : Type
    constructor Wrap : A -> Box[A]

implicit module IntEq : Eq with family T = Int
    export family T : Type = Int
    export define eq(x : Int, y : Int) : Bool !{} =
        return x == y

implicit module BoxEq(E : Eq) : Eq with family T = Box[E.T]
    export family T : Type = Box[E.T]
    export define eq(x : Box[E.T], y : Box[E.T]) : Bool !{} =
        case x motive => Bool
            Wrap(a) =>
                case y motive => Bool
                    Wrap(b) =>
                        E.eq(a, b)

define same[A : Type]({module E : Eq with family T = A}, x : A, y : A) : Bool !{} =
    E.eq(x, y)

define main(n : Int) : Bool !{} =
    let a = (Wrap(n) : Box[Int])
    let b = (Wrap(3) : Box[Int])
    same[Box[Int]](a, b)
```

`same[Box[Int]]` resolves `E` to `BoxEq(IntEq)`. Resolution is:

* **coherent**: when two candidates solve a requirement, the call is refused with both named
  (`implicit-ambiguous`), and when none does, with the requirement named (`implicit-missing`);
* **tabled**: a requirement met again while it is being solved has no solution along that path,
  so an instance that requires itself never loops [@selsam2020tabled];
* **scoped by import**: the candidates are the implicit modules declared in the calling module and
  around it, and those exported by the modules it imports directly.

A constraint that mentions a static binder of the computation (`with family T = A`) is read at the
call's static arguments. A call may leave them out: they are then inferred by unifying each value
parameter's declared type with the type the call states for its argument (a literal, an
annotation, a parameter or typed binding of the enclosing computation, a constructor, or a call),
so `same(a, b)` with `a : Box[Int]` resolves as `same[Box[Int]](a, b)` does. A binder the
arguments leave undetermined is refused by name (`implicit-missing`). The binder is then
determined by the module, so the specialization takes it at that type [@white2015modular;
@dreyer2007modular].

## Diagnostics

| Code | Refuses |
| --- | --- |
| `signature-mismatch` | a module that lacks an item or has one of another kind or type |
| `sharing-mismatch` | an argument for which a sharing constraint does not hold |
| `signature-item` | an item a signature cannot state, or a specification outside a signature |
| `module-abstraction` | an abstract family of a parameter or a sealed module used as a concrete type: generic code gives a value of the family where another type is required, takes a value of another type as the family, or reads the family's values or operations (a constructor, a symbol, an operator, or a member derived for it such as `K.T.show`) where only an instantiation fixes them |
| `module-application` | applying a non-functor, the wrong number of arguments, a functor's members before application, a module where a value is expected, a deduction named as a module (`module X = D`) |
| `module-recursion` | modules or family aliases defined in terms of themselves |
| `implicit-ambiguous`, `implicit-missing` | an implicit module parameter with two solutions, or none |

The decision rests on the types the refusal compared, not on its message. A refusal of generic code
that relates the families of two parameters or sealed modules, such as a body returning `A.T` where
`B.T` is declared or a binder over one alphabet indexing an axis of another, keeps its own code and
message: the two abstractions' families are distinct in the generic code, and an instantiation may or
may not equate them. So does a refusal that is not about what the family is, such as axes selected
out of their written order, or a case that misses the values an abstraction does not name. The type,
axis and operator refusals of generic code write an abstract item as source writes it, such as
`B.Component` or `Sealed.World`.
