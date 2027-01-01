# Equations and normalization

An `equations` block extends a `syntax` declaration to an *equational theory*.
The declared equations determine which terms are provably equal. An *oriented rule*
`name : l ~> r` reduces a term from left to right, while a *law* `name : l = r`
can be used in either direction. The two forms have distinct decision procedures.

1. oriented rules by checked rewriting to normal form (§2 to §4);
2. type-directed laws (eta, surjective pairing, the [monad](https://ncatlab.org/nlab/show/monad) laws) by [normalization by evaluation](https://en.wikipedia.org/wiki/Normalisation_by_evaluation) over a
   typing judgment (§5);
3. every other law, such as associativity and commutativity, by equality saturation (§6).

[`SignatureTheory`][quivers.structural.theories.theory.SignatureTheory] holds the checked theory and its
procedures, and §8 describes the checked computations generated from the rules.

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
    equations [strategy=innermost]
        beta : App(Lam(x. M[x]), N) ~> M[N]
        fst : Fst(Pair(A, B)) ~> A
        assume terminating
```

## 1. Equations over second-order terms

Each side of an equation is a term of the syntax with *metavariables*, in the sense of second-order
equational logic [@fiore2010second; @fiore2010algebraic]. In `App(Lam(x. M[x]), N)`, `x. M[x]` is the
scope of `Lam`, `M` is a metavariable of arity one applied to the bound variable `x`, and `N` is a
metavariable of arity zero. `M[N]` on the right instantiates the scope of `M` with `N`: it is
substitution, carried out on [de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_index) terms as in
[Tree and graph autoencoders §1.2.1](structural.md#121-generated-operations). A bare name is a
nullary constructor when the syntax declares one, a bound variable when an enclosing scope binds it,
and a metavariable otherwise.

Each metavariable gets a sort and an arity from its occurrences: the sort of the position it fills
and the sorts of the variables it is applied to. An equation whose metavariable is used at two
sorts, or whose sides have different sorts, is refused at the equation. Every metavariable of the
right side must occur on the left.

The left side of an oriented rule must lie in Miller's *pattern fragment* [@miller1991logic]: it is
not a bare metavariable, and every metavariable in it is applied to distinct bound variables only.
Matching a pattern against a term then has at most one solution, and a solution is found by
abstracting the term over those variables, so rewriting with such rules is the higher-order pattern
rewriting of Mayr and Nipkow [@mayr1998higher].

## 2. Rewriting and strategies

A rule $l \leadsto r$ rewrites a term $t$ at a position $p$ when $t|_p$ is an instance $l\theta$ of its left
side; the result replaces $t|_p$ by $r\theta$. A term no rule rewrites is a *normal form*. When the
rules terminate (§3) and are confluent (§4), every term has exactly one normal form, and two terms
are equal in the theory of the rules exactly when their normal forms are identical
[@baader1998term; @hamana2017decidable].

The option `strategy` picks where rewriting happens first. It does not change the normal form of a
confluent terminating system; it changes the work done to reach it.

| `strategy` | Order |
|---|---|
| `innermost` (the default) | normalize the arguments of a node, then contract at the node, and normalize the result |
| `outermost` | contract the leftmost-outermost redex, then start again |
| `nodewise` | normalize each node as it is built from normal arguments, so a term assembled bottom up, such as the meaning of a derivation, is never stored unreduced |

The host normalizer memoizes normal forms in a table keyed by the term, whose hash is structural and
cached, so a shared subterm is normalized once. The benchmark `tests/benchmarks/rewriting_strategies.py`
measures the three strategies on the meanings of CCG derivations.

## 3. Termination {#termination}

Termination is established by a *recursive path order* [@dershowitz1982orderings]: a precedence on the
constructors under which every left side is greater than its right side. The check searches for such
a precedence, lexicographic or multiset, over a first-order reading of each rule, in which a
constructor with a scope is an ordinary symbol, every bound variable is one least constant, and a
metavariable is a variable.

This reading is sound for rules whose right-side metavariables are applied to bound variables only.
Instantiating such a metavariable renames variables and never copies a term into a scope, so a
decrease in the order on the first-order reading is a decrease on every instance. A rule whose right
side instantiates a metavariable with a term, as `beta` does, is not ordered by this argument, and
the theory refuses it with the rule's name unless the block declares `assume terminating`. That
declaration records termination as an [`Assumed`][quivers.core.laws.Assumed] law of the syntax
instead of a [`Proved`][quivers.core.laws.Proved] one. The law registry thus distinguishes a proved
property from a declared one, and a non-terminating system declared terminating may loop at run
time; the host normalizer bounds the number of steps and raises
[`RewriteLimitExceeded`][quivers.structural.rewriting.RewriteLimitExceeded] when the bound is reached.

## 4. Confluence {#confluence}

Two rules *overlap* when the left side of one unifies with a non-metavariable subterm of the other.
Each overlap gives a *critical pair*: the two results of rewriting the overlapping term, the *peak*,
with either rule. The overlaps are computed by higher-order pattern unification, which is decidable
and has most general unifiers on the pattern fragment [@miller1991logic]. Every metavariable left
unsolved by the unifier is replaced by a fresh generic constant, both results are normalized, and the
pair *joins* when the normal forms are identical.

By the critical pair lemma for pattern rewrite systems, a terminating system is confluent when every
critical pair joins [@mayr1998higher]. The check therefore records:

- confluence as proved, when termination is proved and every critical pair joins;
- confluence as assumed, when termination is assumed and every critical pair joins, since joinable
  critical pairs give only local confluence and Newman's lemma needs termination;
- a refusal, when some critical pair does not join. The message gives the two rules and prints the
  peak and the two normal forms, so a non-confluent rule set is reported with its witness.

## 5. Type-directed laws: normalization by evaluation

Eta for functions, surjective pairing for products, and the monad laws relate terms whose shape
depends on their type, such as `F = Lam(x. App(F, x))` at a function type. No terminating
orientation of these laws decides them in general, so a theory decides them by *normalization by
evaluation* [@berger1991inverse]: a term is evaluated into a semantic domain built from host
functions, pairs, and computations, and read back at its type, which yields its beta-eta-long normal
form. Computations use Filinski's residualizing monad [@filinski2001normalization], which validates
the three monad laws.

The structures are recognized from the declared laws, never from constructor names. Each law is
matched against the schemas of a function structure (beta and eta), a product structure (two
projections and surjective pairing), and a monad (two unit laws and associativity), with the
constructors as unknowns. A structure is used only when every one of its laws is declared, since
normalizing with a missing law would identify terms the theory does not. The type former of each
structure is read from the typing judgment the option `typing=J` names (see
[Judgments](judgments.md)), and the types of a term's parts come from a derivation of the term in
that judgment. A theory with type-directed laws and no `typing` option is refused, and the refusal lists the laws.

## 6. Laws by equality saturation

The remaining laws are decided by equality saturation [@willsey2021egg]. An
[e-graph](https://en.wikipedia.org/wiki/E-graph) holds a set of terms closed under congruence; each
law is applied in both directions until no new equality is found or a limit is reached; and a term of
least cost is extracted from the class of the input. The option `cost=size` sums one per node and
`cost=depth` takes the deepest path; a theory with saturation laws and no `cost` option is refused.

Terms with binders are stored in a *slotted* e-graph [@schneider2025slotted]. A class abstracts the
free variables of its terms into slots, so the body of one abstraction placed at two depths is one
class, and a class records the slot permutations it is invariant under, so a commutative operation
is a symmetry of one class. The backend accepts a law when it is *regular and renaming*: both sides
are patterns whose metavariables are applied to bound variables only, and they use the same
metavariables. Instantiating such a law renames and never substitutes a term, which is what slots
express. A law outside this class is refused with the property it lacks.

## 7. Deciding the theory

[`SignatureTheory.normalize`][quivers.structural.theories.theory.SignatureTheory.normalize] applies rewriting,
then normalization by evaluation, then saturation, and repeats until the term no longer changes.
Each step replaces a term by one the theory proves equal, so the result is equal to the input.
[`SignatureTheory.equal_modulo`][quivers.structural.theories.theory.SignatureTheory.equal_modulo] compares the
normal forms of two terms and, when the theory has saturation laws, also saturates both terms
together.

The procedure is sound: it reports equal only terms that the theory proves equal. It is complete
for the theory of a confluent terminating rule set, by §2, and for the type-directed structures over
the rules, by the correctness of normalization by evaluation. It is not complete in general once
saturation laws are present, since saturation stops at its limit; a pair it cannot relate is
reported unequal.

## 8. Generated computations

Oriented rules also compile to checked computations of the module, one set per object sort `s` of a
syntax `Σ`, beside the operations of
[Tree and graph autoencoders §1.2.1](structural.md#121-generated-operations):

| Computation | Type | Meaning |
|---|---|---|
| `Σ.s.rewrite` | `Σ.s -> Σ.s.Step` | contract the root by the first rule, in declaration order, that matches: `Σ.s.Step.some(u)`, or `Σ.s.Step.none` |
| `Σ.s.step` | `Σ.s -> Σ.s.Step` | under `strategy=outermost`: contract the leftmost-outermost redex |
| `Σ.s.normalize` | `Σ.s -> Σ.s` | the normal form under the declared strategy |
| `Σ.s.build.C` | the fields of `C` `-> Σ.s` | under `strategy=nodewise`: for all arguments, a term equal to `C` of them modulo the equations; for arguments in normal form, the normal form of that node |
| `Σ.s.equal_modulo` | `Σ.s, Σ.s -> Bool` | equality of normal forms |

Matching compiles to nested case analysis on the left side. A repeated metavariable compares its
occurrences with `Σ.s.eq`, and a metavariable that does not take the binders around it must not
use them, which `Σ.s.occurs.v` checks for the binders of each sort $v$, and is lowered out of them
with `Σ.s.shift.v`. The right side instantiates a metavariable with `Σ.s.shift.v` and `Σ.s.subst.v`. The generated computations cover the
rule sets whose left-side metavariables take all of the binders around them, innermost last, or none
of them, over a syntax whose data sorts each hold one type of value, so that terms can be compared. A
syntax whose rules fall outside this fragment declares none of these computations, and its theory is
decided on the host by `Program.theories`.

Under `strategy=nodewise`, `Σ.s.build.C` contracts the node by the first rule that matches and
assembles that rule's right side with builders. A part of a normal term is normal, and so is its
image under an injective renaming of variables, so a metavariable's solution is used as it is, unless
the right side substitutes into it, when the instance is normalized. `Σ.s.normalize` builds each node with its
builder. When no rule substitutes, and the arguments a right side gives its builders decrease
from the fields of the left side, as they do for unit laws and for associativity, the
[size-change check](../reference/qvr/computations.md#totality) proves both computations total, and the
rules of a deduction may call them.

The generated computations agree with the host normalizer on every term under each strategy, which the
test suite checks differentially.

## 9. Extensions and inherited equality {#extensions}

A syntax $S$ whose sort $G$ extends the sort $F$ of a syntax $A$ copies the constructors into $F$ and
adds others ([Extending a sort](../reference/qvr/object-languages.md#extending-a-sort)). The
generated $e = {}$`embed` maps a term of $F$ to the same term over the copies, and is the identity on
sorts that are not extended. It is injective, and each inherited equation holds in $S$ of the copies,
so $f =_A g$ implies $e(f) =_S e(g)$. The extension is *conservative* when the converse holds: $e$
*reflects* equality. An added equation can break this, and
[`reflects_equality`][quivers.structural.conservativity.reflects_equality] looks for one of three
sufficient conditions. An occurrence in a pattern is *kept* when it is outside the arguments of every
metavariable. A kept constructor is part of every instance of the pattern, whereas $N[C]$ loses $C$
when $N$ ignores its argument.

**Headed.** Every added equation has an added constructor at the head of both sides, and every sort
$F$ whose extension gains a constructor has a closed term $c_F$ in $A$. Let $r$ map a term of $S$ over
the sorts of $A$ and their extensions to a term of $A$, by undoing the copies and by replacing each
subterm that an added constructor heads by $c_F$. Since $c_F$ is closed, $r$ commutes with
substitution, and $r(e(f)) = f$. An instance of an inherited equation goes to an instance of it, and
an instance of an added equation goes to $c_F = c_F$. A derivation of $e(f) =_S e(g)$ therefore goes
to one of $f =_A g$.

**Kept.** Every added equation has a kept added constructor on both sides, and each metavariable of an
inherited equation has a kept occurrence on both sides. No step from a term without added
constructors then introduces one. An added equation does not apply to such a term in either direction.
In an inherited equation the value of each metavariable is part of the term, so it has no added
constructor, and the other side has the same metavariables. Every derivation from $e(f)$ is thus the
image of one in $A$.

**Rewritten.** Every equation is a rule, every added rule has an added constructor in its left side,
and the rules terminate and are confluent (§3, §4). If $e(f) =_S e(g)$, both reduce to a common term.
The constructors of a left side are kept, because its metavariables are applied to bound variables, so
an added rule applies to no term without added constructors, and the other rules lead from such a term
to such a term. Both reductions are images of reductions in $A$. When termination is assumed, the
claim rests on that assumption.

The premises on dropped metavariables and on closed terms are needed. Take the inherited law
$K(M, X) = X$, which drops $M$, and the added equation $K(C(Z), X) = J(C(Z))$ for an added $C$ and an
inherited $J$. Then $X = K(C(Z), X) = J(C(Z)) = K(C(Z), Y) = Y$. Similarly, let a sort $E$ of $A$ have
no closed term, and let $A$ have the laws $K(M, X) = X$ and $K(M, X) = J(M)$ for $M$ of sort $E$. They
have no closed instance in $A$, and as soon as $S$ adds a constant to the extension of $E$, all terms
are equal without any added equation.

A theory for which a condition holds carries the claim
[`REFLECTION`][quivers.structural.conservativity.REFLECTION] with its evidence. The conditions are
sufficient only. A theory with type-directed laws gets no claim, and a sort counts as having a closed
term only when one can be built without a value of a constant sort or a reference of an index sort.
`equations [extension=conservative]` requires the claim of the syntax that states it.
