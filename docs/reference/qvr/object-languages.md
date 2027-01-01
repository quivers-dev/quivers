# Object languages: syntax, equations, and judgments

To define an object language, use `syntax` to declare its terms and binders. An `equations`
block states which terms are equal and how to normalize them. A `judgment` can then define a
relation over those terms, such as a typing relation for the lambda calculus. For the
formal definitions, see [Tree and graph autoencoders §1](../../semantics/structural.md#1-signatures),
[Equations and normalization](../../semantics/equations.md), and
[Judgments](../../semantics/judgments.md).

## Syntax declarations

<!-- compile: cumulative -->
```qvr
syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Const : Name -> Term
        App : Term, Term -> Term
        Lam : (x : Term).Term -> Term
        Let : Term, (x : Term).Term -> Term
        TLam : (ty : Type), (x : Term : ty).Term -> Term
```

Each argument of a constructor is one of:

| Form | Meaning |
| --- | --- |
| `S` | an argument of sort `S` |
| `(l : S)` | an argument of sort `S` labeled `l`, which a later bound variable may name as its annotation |
| `(x_1 : V_1, ..., x_n : V_n).S` | an argument of sort `S` in whose scope the variables `x_1`, ..., `x_n` of sorts `V_i` are bound; the last is the innermost |
| `(x : V : l).S` | a bound variable annotated by the earlier labeled argument `l` |

The binding arity is per argument, so `Let` binds `x` in its second argument only. Bound variable
names are display names: terms are stored with [de Bruijn indices](https://en.wikipedia.org/wiki/De_Bruijn_index), so alpha-equivalent terms are
equal. A constructor with no arguments is written `C : S`. The `sorts` block gives each sort the
kind `object`, `data`, or `index`. A `data` sort may state the type of its values with
`[type=Int]`, `[type=String]` or `[type=Real]`, and may close them with a vocabulary,
`[vocab=["a", "b"]]`, or with both, `[type=Int, vocab=[0, 1, 2]]`. Without a stated type the
values take the type of the vocabulary's literals, and `String` when there is no vocabulary. Every
literal of the vocabulary must be a value of the stated type, and a value outside the vocabulary is
refused: a literal where a program, a `case` branch or a rule writes it, and any other value where
it becomes a structural term. A value a program computes, such as `Hyp(n + 1)`, has the sort's
value type, so the checker does not refuse it, and it is refused only when it becomes a structural
term.

An argument of an `index` sort is a variable reference: its value is the de Bruijn index of a
variable in scope whose sort is that index sort, bound by an argument such as `(h : Index).S`.
Shifting the variables of that sort renumbers it, and substitution for a variable of an object sort
leaves it as written, since the two are numbered apart
([Variables of several sorts](#variables-of-several-sorts)). A plain number that no binder
renames, such as a position in a list, is an argument of a `data [type=Int]` sort: unlike an
`index` argument it refers to no variable, so shifting, substitution and instantiation leave it as
written.

A `data` sort may also hold the values of any closed type in scope whose equality is decidable,
named, as in `Tag : data [type=Mark]`, or applied to its arguments, as in `Gloss : data
[type=std.data.Option[Int]]`, and a constructor argument may name such a type directly, another
syntax's sort among them, as `Given : Types.Type -> Annotation` does. Either is a constant of the
signature: an opaque leaf that a derived `Fold` or `Quote` passes to its clause whole. Equality
compares it as `==` compares values of its type, by constructor and fields, when the type is a closed
family of exact values, whether or not `Eq` is derived for it, and otherwise by the type's `eq`
instance, declared or derived. A family applied to arguments compares by its `eq` instance when it
has one. A type with neither equality is refused at the option or argument that names it. A binder binds only the sorts of its own syntax, so
shifting, substitution and instantiation leave a constant as written, together with every variable
of its own syntax inside it, and binding a variable of another syntax's sort is refused. A
deduction's slot may hold a term with a constant inside. A constant states no vocabulary, and an
`encoder` or `decoder` over a syntax with a constant is refused at its declaration, since the values
of a constant have no embedding.

Terms of a syntax may also be written in user notation, `[| λx. x |]`, with binders by name; see
[Notation and quotation](notation.md).

Use `syntax` when you want named binders in source and a separate typing `judgment`.
For an intrinsically typed representation, an indexed family can encode the typing
rules in its constructors. The [weighted CCG example](source/reindexed_question.qvr)
uses the [standard-library term builder](../stdlib/syntax/typed_lambda/derive.qvr.md)
with its own index of semantic types. The family `Bound(g, t)` selects a binder
of type `t` in context `g`. `Here` and `There`
are defined once for all variables. Each `Lam` extends the context, and repeated
`There` steps reach any enclosing binder. QVR infers their static arguments from
the surrounding term.

<!-- compile: qiec -->
```qvr
import std.syntax.typed_lambda as L
open L

define first() : Term(Empty, Arr(Base, Arr(Next(Base), Base))) !{} =
    return Lam(Lam(Var(V1())))
```

This builds $\lambda x.\,\lambda y.\,x$. The type of `x` is `Base`, and the
type of the skipped binder `y` is `Next(Base)`.

[`std.syntax.typed_lambda`](../stdlib/syntax/typed_lambda.qvr.md) provides
`define_named`, a declaration splice that resolves named binders before
checking the term.
The definition below is the same one written with names and a locally declared index.

<!-- compile: qiec -->
```qvr
import std.syntax.typed_lambda as Terms

$Terms.declare_terms(([| index TypeCode = Base | Next(TypeCode) |] : SynDecl))

$Terms.define_named(([|
    define first() : Term(Empty, Arr(Base, Arr(Next(Base), Base))) !{} =
        return x -> y -> x
|] : SynDecl))
```

Run the file defining the local index as the root module when using these
splices. References introduced by a splice after module flattening use that
root scope.

## The families of a syntax

Each object sort `S` of a syntax `Σ` is a checked family `Σ.S` whose constructors are the syntax's
constructors into `S`, plus the variable constructor `Σ.S.var(index : Int)`. A program, `define`,
encoder, or decoder uses these values like any other family: it builds them with constructors, takes
them apart with `case`, and passes them as arguments.

<!-- compile: cumulative -->
```qvr
define size(t : Lambda.Term) : Int !{} =
    case t motive => Int
        Lambda.Term.var(i) =>
            return 1
        Const(n) =>
            return 1
        App(f, a) =>
            let left <- size(f)
            let right <- size(a)
            return left + right + 1
        Lam(body) =>
            let inner <- size(body)
            return inner + 1
        Let(value, body) =>
            let left <- size(value)
            let right <- size(body)
            return left + right + 1
        TLam(ty, body) =>
            let inner <- size(body)
            return inner + 1
```

A bound argument holds its body, in which `Σ.S.var(0)` is the innermost bound variable of sort `S`.
On the host,
`Program.run` accepts and returns [`Term`][quivers.structural.signature.Term] values for these
families, and `Program.syntaxes` maps each syntax to its
[`Signature`][quivers.structural.signature.Signature].

## Variables of several sorts

The variables of each sort have indices of their own: `Σ.S.var(i)` is the `i`-th enclosing binder of
sort `S`, counted from the innermost, and a binder of another sort does not count. A syntax whose
binders all have one sort reads as if there were one numbering. In a syntax of proofs, where one
constructor binds a term and another a hypothesis, the two are numbered apart, and `Hyp : index` is a
sort of variables that only an argument names.

<!-- compile: standalone -->
```qvr
syntax Proofs
    sorts
        Term : object
        Proof : object
        Hyp : index
        Name : data
    constructors
        Con : Name -> Term
        Use : Hyp -> Proof
        At : Proof, Term -> Proof
        ForAll : (x : Term).Proof -> Proof
        Assume : (h : Hyp).Proof -> Proof

test "each sort of variables has its own indices" =
    let used = At(Use(0), Proofs.Term.var(0))
    let either = ForAll(Assume(used))
    let order = Assume(ForAll(used))
    expect Proofs.Proof.show(either) == "ForAll(x0. Assume(h1. At(Use(h1), x0)))"
    expect Proofs.Proof.show(order) == "Assume(h0. ForAll(x1. At(Use(h0), x1)))"

test "an operation moves the variables of the sort it names" =
    let open = At(Use(0), Proofs.Term.var(0))
    expect Proofs.Proof.eq(Proofs.Proof.shift.Term(open, 0, 1), At(Use(0), Proofs.Term.var(1)))
    expect Proofs.Proof.eq(Proofs.Proof.shift.Hyp(open, 0, 1), At(Use(1), Proofs.Term.var(0)))
```

In both proofs, `Use(0)` refers to the hypothesis and `Proofs.Term.var(0)` to the term, whichever binder is
inside the other. [Stark, Schäfer and Kaiser (2019)](https://doi.org/10.1145/3293880.3294101) number
the variables of each sort apart in the same way.

The host terms of [`quivers.structural.signature`][quivers.structural.signature] number variables the
same way: `bound_var("Term", 0)` is `Proofs.Term.var(0)`, and a hypothesis is written by its number.

## Extending a syntax

`syntax S extends A, B` gives `S` every sort, constructor and equation of `A` and `B`, and of the
syntaxes they extend, beside its own. A syntax of proofs can thus use the formulas of a syntax that
another module declares:

<!-- compile: standalone -->
```qvr
module Logic
    export syntax FirstOrder
        sorts
            Term : object
            Formula : object
            Name : data
        constructors
            Pred : Name, Term -> Formula
            Forall : (x : Term).Formula -> Formula

    export define reflexive() : FirstOrder.Formula !{} =
        return Forall(Pred("p", FirstOrder.Term.var(0)))

syntax Proofs extends Logic.FirstOrder
    sorts
        Derivation : object
        Hyp : index
    constructors
        Assume : Hyp -> Derivation
        Discharge : Formula, (h : Hyp).Derivation -> Derivation
        Generalize : (x : Term).Derivation -> Derivation

define identity() : Proofs.Derivation !{} =
    let formula <- Logic.reflexive()
    return Generalize(Discharge(formula, Assume(0)))
```

An inherited sort keeps its family. `Proofs.Formula` and `Logic.FirstOrder.Formula` are two names of
one type, so a formula built by a function over `FirstOrder` is an argument of `Discharge` as it
stands. In the body of `Proofs` the inherited names are written bare. The generated operations of
`Proofs` act on inherited terms too: `Proofs.Derivation.subst.Term` replaces a term variable in the
formulas of a derivation. A notation for `FirstOrder` writes the formulas inside a quotation of a
derivation, and equations of `FirstOrder` normalize them there.

A syntax that several extended syntaxes extend is included once. An extension declares sorts,
constructors into those sorts, and equations between their terms:

| Refused, with code `syntax-extension` | Reason and remedy |
| --- | --- |
| a sort or constructor that the syntax already has from one it extends, or two extended syntaxes that each declare it | one name would denote two declarations; rename one of them, both of which the message locates |
| a constructor that builds a term of an inherited sort | a function over the extended syntax covers its constructors, and would meet one it has no case for; declare the constructor in the extended syntax, or a sort of the extension that holds the inherited one |
| a binder of an inherited object sort that no constructor of the extended syntaxes binds | terms of that sort have no variables; bind the sort where it is declared |
| an equation between terms of an inherited sort | a type has one equality wherever its values are used; state the equation in the extended syntax |
| a name after `extends` that is no syntax, or a syntax that extends itself | |

An `equations` block of the extension states its own `typing` option. A bare argument type that is
both an inherited sort and a type in scope is the sort.

### Extending a sort

A sort line with `extends` declares a new sort that has the constructors of an inherited sort and
those the syntax adds:

<!-- compile: standalone -->
```qvr
syntax Propositional
    sorts
        Term : object
        Formula : object
        Name : data
    constructors
        Con : Name -> Term
        Atom : Name -> Formula
        Neg : Formula -> Formula
        Conj : Formula, Formula -> Formula
    equations
        twice : Neg(Neg(M)) ~> M

syntax FirstOrder extends Propositional
    sorts
        Quantified : object extends Formula
        Subject : object extends Term
    constructors
        Pred : Name, Subject -> Quantified
        Forall : (x : Subject).Quantified -> Quantified
    equations [extension=conservative]
        vacuous : Forall(x. Forall(y. M)) ~> Forall(x. M)

define closure(p : Propositional.Formula) : FirstOrder.Quantified !{} =
    let formula <- FirstOrder.Quantified.embed(p)
    return Forall(Conj(formula, Pred("walks", FirstOrder.Subject.var(0))))
```

The `extends` lines of a syntax are one map of sorts, applied to the arguments, the binders and the
result of every constructor of an extended sort. `Quantified` thus has `Neg : Quantified ->
Quantified` and `Conj : Quantified, Quantified -> Quantified`. A copied constructor keeps its name,
which is read at the sort its place expects. At the head of an equation or of a notation's template
no sort is expected, and a name that several sorts have is written with its sort, `Quantified.Conj`.

`FirstOrder.Quantified.embed` maps a formula to the same formula of the new sort. It commutes with
the constructors, `shift` and `subst`, and distinct formulas have distinct images. It commutes with
`normalize` when every added rule has an added constructor in its left side; an added rule over copied
constructors alone rewrites embedded formulas too. The
inherited equations hold of every term of the new sort, so `Neg(Neg(M)) ~> M` rewrites below a
quantifier as well. `assume terminating` is not inherited. A derived `Fold` for `Quantified` takes
the functions of a fold for `Formula`, in their order, and then those of the added constructors, and
agrees with the fold for `Formula` on embedded formulas.

An added equation may equate two embedded formulas that are not equal as formulas of the extended
sort, as double negation over an intuitionistic syntax does. `equations [extension=conservative]`
refuses the syntax unless it is shown that this does not happen
([Equations and normalization §9](../../semantics/equations.md#extensions)); without the option,
equality may be coarser on embedded terms.

| Refused, with code `syntax-extension` | Reason |
| --- | --- |
| two sorts that extend one sort | a copied argument of that sort would have two readings |
| a sort that extends one of a mutually recursive group without the others | the terms of the group contain each other and have one fold; the message lists the sorts to extend |
| a sort that extends a data or index sort, or a sort that is not inherited | there are no constructors to copy |
| an added constructor with the name of an inherited one | one name would denote two constructors of the sort |

## Generated term operations

For each object sort `S` of a syntax `Σ`, the module contains these checked computations, generated
from the declaration:

| Computation | Meaning |
| --- | --- |
| `Σ.S.shift.V(t, cutoff, amount)` | add `amount` to the index of every free variable of sort `V` in `t` at or above `cutoff` |
| `Σ.S.subst.V(t, index, value)` | substitute `value` of sort `V`, a term of the context without that variable, for the variable `index` of sort `V`, weakening `value` past each binder it crosses and lowering the indices of sort `V` above `index` |
| `Σ.S.instantiate.V(t, value)` | substitute for the innermost variable of sort `V` of a scope body |
| `Σ.S.occurs.V(t, index)` | whether the variable `index` of sort `V` is free in `t` |
| `Σ.S.eq(a, b)` | alpha-equality, which is structural equality on de Bruijn terms |
| `Σ.S.ord(a, b)` | a total order agreeing with `eq`, as `-1`, `0`, or `1` |
| `Σ.S.hash(t)` | a hash agreeing with `eq` |
| `Σ.S.show(t)` | the term printed with fresh variable names |

`shift.V` and `occurs.V` are generated for every sort `V` some constructor binds a variable of, and
`subst.V` and `instantiate.V` for the object sorts among them. `eq`, `ord`, and `hash` are generated when every data sort of the syntax holds one type of value, and
`show` when every data sort holds strings or integers. A constant meets each condition through its
type: `eq` always, and `ord`, `hash` and `show` when the type has that instance. `Σ.Names` then holds the display names of the
bound variables, so a sort of such a syntax is not named `Names`. Each operation agrees with its host counterpart in
[`quivers.structural.binding`][quivers.structural.binding].

## Equations

```qvr
syntax Lambda
    sorts
        Term : object
        Name : data
    constructors
        Const : Name -> Term
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
        Pair : Term, Term -> Term
        Fst : Term -> Term
    equations [strategy=nodewise]
        beta : App(Lam(x. M[x]), N) ~> M[N]
        fst : Fst(Pair(A, B)) ~> A
        assume terminating
```

| Form | Meaning |
| --- | --- |
| `name : l ~> r` | an oriented rule, used left to right; `l` must be a Miller pattern |
| `name : l = r` | a law, used in both directions |
| `x y. body` | a scope binding `x` and `y` in `body`, as an argument of a constructor that binds them |
| `M[a, b]` | the metavariable `M` of arity two, instantiated at `a` and `b` |
| `C(n)` at a data position | the data metavariable `n`: it matches the data value there, takes no arguments, and must not also stand for a term |
| `assume terminating` | record termination of the rules as an assumed law instead of proving it |

The block's options are:

| Option | Values | Meaning |
| --- | --- | --- |
| `strategy` | `innermost` (default), `outermost`, `nodewise` | where rewriting contracts first |
| `cost` | `size`, `depth` | the extraction cost for laws decided by equality saturation |
| `extension` | `conservative` | require that no equation of the block equates inherited terms that are not equal already ([Extending a sort](#extending-a-sort)) |
| `typing` | a judgment name | the typing judgment that eta, surjective pairing, and [monad](https://ncatlab.org/nlab/show/monad) laws are normalized over |

At compile time the rules are checked: their termination is proved by a recursive path order or
assumed, every critical pair must join, and a law is routed to [normalization by evaluation](https://en.wikipedia.org/wiki/Normalisation_by_evaluation) or to
equality saturation by its shape
([Equations and normalization](../../semantics/equations.md)). A failure is reported at the
syntax or the equation, with the rule and, for a critical pair, the peak and the two normal forms.

The checked theory is `Program.theories[name]`, a
[`SignatureTheory`][quivers.structural.theories.theory.SignatureTheory] with `normalize` and `equal_modulo`.
When the rules are in the supported fragment, the module also contains `Σ.S.rewrite`,
`Σ.S.normalize`, `Σ.S.equal_modulo`, `Σ.S.step` under `strategy=outermost`, and the normalizing
builders `Σ.S.build.C` under `strategy=nodewise`
([Equations and normalization §8](../../semantics/equations.md#8-generated-computations)).
For all arguments, `build.C(args)` is equal to `C(args)` modulo the equations. For arguments in
normal form, such as the results of other builders, it is in normal form too: it is
`normalize(C(args))`. Quivers does not check that an argument is in normal form, so a caller that
holds terms built in another way normalizes them first.

## Judgments

A judgment over the `Lambda` syntax above:

<!-- compile: cumulative -->
```qvr
judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o")) #[weight=0.5]
    rule id[a] : |- Ty(ctx, Const("id"), Arr(a, a))
```

| Form | Meaning |
| --- | --- |
| `a : S in`, `a : S out` | an argument of sort `S`, given or computed |
| `ctx : Context[T] in` | a context of `T` terms for the free variables of the scoped argument |
| `(ctx, x : A)` | `ctx` extended by a variable `x` with entry `A` |
| `lookup(ctx, i, A)` | the entry `A` of variable `i` |
| `S.var(i)` | a variable of the scoped sort, with index `i` |
| `Const(n)` | `n` at a data position stands for the data value there; the rule passes it on to its premises and outputs |
| `rule r[a, b] : ...` | a rule whose names `a`, `b` are schematic, renamed apart at each use |
| `#[weight=w]` | the rule's weight on the chart |

Two options can follow the argument list, separated by a comma.

| Option | Meaning |
| --- | --- |
| `lexicon=G` | every lexical entry of the deduction `G` is typed in the empty context at compile time, and an entry without a typing fails `qvr check` at the entry |
| `budget=n` | the greatest height of a derivation, a positive integer, where an axiom or a `lookup` fact has height 1 |

A premise may be any judgment over the same syntax or over one that syntax `extends`. The sorts of a
judgment and of the judgments its rules use must all belong to one syntax.

A judgment needs a `budget` only if some cycle of its premises makes no input smaller
([the criterion](../../semantics/judgments.md#6-guarantees-and-limits)). Without one, a call of the
judgment, or a lexicon it checks, is refused with the cycle. A search that ends at the budget makes
`J.infer` return an error value. A Bool could not say so, and thus `J.check` is refused for a judgment
that states a budget or has a premise that does; `J.explain` takes the same arguments.

The words `judgment` and
`out` are keywords only where a judgment declaration or a mode can start, and `syntax` only where a
declaration can start, so each can still name a program, a parameter, or an atom.

We can use the rules above to ask whether a term has a particular type. For instance,
the constant `c` has type `o`, so we cannot apply it to itself.

<!-- compile: cumulative -->
```qvr
define constant_has_base_type() : Bool !{} =
    Ty.check(Const("c"), Base("o"))

define self_application_fails() : Bool !{} =
    let r <- Ty.infer(App(Const("c"), Const("c")))
    case r
        Err(_) =>
            return true
        Ok(_) =>
            return false
```

`Ty.check` asks whether there is a derivation with the given output. `Ty.infer` asks
for the output of the first derivation. The solver tries rules in declaration
order. If two rules assign different types to the same term, `Ty.check` accepts
both types and `Ty.infer` picks the first. Two proofs of the same typing give
the same answer. Inference returns `Ok(ty)` if the first derivation
determines a type, and `Err(failure)` if search fails or leaves a variable unsolved.
Thus a polymorphic constant may check at a particular type even when inference
alone cannot determine its type.

`Ty.explain` takes the arguments of `Ty.check` and returns `Ok` where `Ty.check` is
true, and otherwise `Err(failure)`. A failure is a value of a family generated under the judgment's
name:

| Constructor of `Ty.Failure` | Meaning |
| --- | --- |
| `Within(rule, premise, failure)` | the premise of the rule, counted from 0, fails for the reason inside |
| `Concluding(rule, failure)` | the rule matches the inputs and its conclusion has another output |
| `Unbound(index, size)` | a `lookup` in a context with `size` entries finds no entry |
| `Clash(left, right)` | the term a rule requires and the one it met have no common instance |
| `Cyclic(unknown, part, left, right)` | an equation asks for a term that contains itself |
| `NoRule(judgment, inputs)` | no rule concludes the judgment from the inputs |
| `Exhausted(judgment, budget)` | a derivation would be higher than the stated budget |
| `OutsideFragment(left, right)` | an equation is not one of higher-order patterns |
| `Undetermined(result)` | the output keeps unknowns, for `infer` only |

The failure is that of the first failing premise of the first rule in declaration order whose
conclusion matches the inputs ([the definition](../../semantics/judgments.md)). A rule is a value of
`Ty.Rule`, such as `Ty.Rule.app`, and `Ty.Rule.K.r` is the rule `r` of another judgment `K`. The
terms are values of `Ty.Open`, which has a constructor for each one of the syntax, such as
`Ty.Open.Arr`, one for the variables and one for the data values of a sort, `Ty.Open.Term.var(i)` and
`Ty.Open.Name.value(s)`, and `Ty.Unknown(n)` for an unknown. The inputs are a list of `Ty.Inputs.Nil`
and `Ty.Inputs.Cons`, where a context is `Ty.Context(entries)`. A program can thus find the rule and
the term at fault, and `Ty.Failure.show(failure)` writes them out:

<!-- compile: cumulative -->
```qvr
define missing_function() : String !{} =
    let r <- Ty.infer(App(Const("c"), Const("c")))
    case r
        Err(Ty.Failure.Within(Ty.Rule.app, 0, Ty.Failure.Concluding(_, Ty.Failure.Clash(Ty.Open.Base(Ty.Open.Name.value(b)), _)))) =>
            return b + " is no function type"
        Err(failure) =>
            Ty.Failure.show(failure)
        Ok(_) =>
            return "typed"
```

Both calls of `Ty.check` and `Ty.infer` above use the empty context. With `import std.data as D`, the explicit
context is a `D.List[Lambda.Type]` in order of introduction. The last entry
corresponds to index zero. For instance, `Ty.check(D.Cons(Base("o"), D.Nil),
Lambda.Term.var(0), Base("o"))` succeeds. Both forms of inference return the
same variant with labels `Ok` and `Err`, whether or not the module imports
`std.data`. The [generated members](generated-computations.md#judgment-declarations)
use the same rules as the Python interface.

The compiled judgment is `Program.judgments[name]`, a
[`JudgmentSystem`][quivers.structural.theories.judgments.JudgmentSystem] with `solve`, `infer`, and `chart`
([Judgments](../../semantics/judgments.md)).

The standard library defines unannotated lambda terms in
[`std.syntax.lambda`](../stdlib/syntax/lambda.qvr.md) and their separate
Curry-style typing judgment in [`std.syntax.types`](../stdlib/syntax/types.qvr.md).

## Deduction binders

A deduction's `binders` line lists the constructors of its logical forms that bind a variable in
their first argument, as in `Lam(x, App(bark, Var(x)))`. Each bound variable is renamed to the
canonical name of its de Bruijn level, so alpha-equivalent logical forms are one chart item.
