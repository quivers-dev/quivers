# Judgments

A `judgment` declaration assigns modes to its arguments and defines a relation over
terms of a `syntax` by inference rules. Once the compiler checks the modes, the
declaration can check or infer a judgment, run a chart deduction under any
[semiring](https://en.wikipedia.org/wiki/Semiring), or check a deduction's lexicon
during compilation.

The rules have the form used for [weighted deduction](grammar.md). Their arguments
range over the second-order terms of [Equations and normalization §1](equations.md#1-equations-over-second-order-terms),
which lets the same formalism express relations over object languages with binding
[@sewell2010ott; @pientka2010beluga].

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

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o"))
    rule id[a] : |- Ty(ctx, Const("id"), Arr(a, a))
```

## 1. Forms, contexts, and rules

A judgment form $J(a_1 : S_1\ m_1, \dots, a_n : S_n\ m_n)$ names a sort $S_i$ of one syntax and a mode
$m_i \in \{\mathtt{in}, \mathtt{out}\}$ for each argument. At most one argument has the sort
$\mathtt{Context}[T]$, a list of terms of sort $T$. The argument whose sort the syntax binds variables
of is *scoped* by the context: its free variable with [de Bruijn index](https://en.wikipedia.org/wiki/De_Bruijn_index) $i$ has the $i$-th entry of the
context, counted from the innermost, as its $T$. The context extension $(\Gamma, x : A)$ is the
context of a body that binds $x$; the built-in judgment $\mathtt{lookup}(\Gamma, i, A)$, with modes
`in`, `in`, `out`, reads an entry; and the pattern `S.var(i)` matches a variable of the scoped sort
$S$. An index that names no entry, a negative one included, is a failure of `lookup`: the judgment
does not hold of the term.

A rule

$$
\frac{P_1 \quad \cdots \quad P_k}{C}
\qquad \text{written} \qquad
\mathtt{rule}\ r[\vec a] : P_1, \dots, P_k \vdash C
$$

has premises and a conclusion that are instances of judgment forms over terms with metavariables.
The names in the bracket $[\vec a]$ are *schematic*: each use of the rule renames them apart, so a
rule without premises is an axiom scheme, as for the constant `id` above, whose type is
$a \to a$ for every type $a$.

## 2. Modes

Modes fix which arguments a derivation search is given and which it computes, in the manner of
bidirectional typing [@dunfield2021bidirectional]. The mode check reads a rule as a procedure: the
inputs of the conclusion determine their variables; the premises are read left to right, and each
premise may use the variables determined so far and determines the variables of its outputs; at the
end, every variable of an output of the conclusion must be determined. A rule that fails is refused
at the rule, naming the variable no input or earlier premise determines. A variable the inputs do not
fix, such as $A$ in `app` before the first premise has run, becomes a unification variable whose
value a later premise solves.

## 3. Checking and inference

A well-moded judgment runs as a syntax-directed search. For a goal $J(\vec u)$ with its inputs given:

1. The candidate rules are those whose conclusion has the head constructor of the scoped input,
   found by an index on head constructors.
2. The scoped input is matched against the conclusion's pattern by second-order pattern matching,
   which binds each metavariable of a scope to an abstraction of the input. The other arguments are
   unified with the conclusion's arguments by first-order unification.
3. The premises are solved in order. An extended context $(\Gamma, x : A)$ in a premise makes $x$ the
   new innermost variable of the scoped argument, and an instance $M[x]$ instantiates the
   abstraction bound to $M$ at that variable.
4. Unification variables shared between premises carry their solutions forward, as in
   constraint-based elaboration [@pottier2014hindley]. Where a premise relates terms under a binder,
   the constraint is solved by higher-order pattern unification, which is decidable with most general
   unifiers on Miller's fragment [@miller1991logic; @abel2011higher].

A derivation is a tree of rule instances whose leaves are axioms and `lookup` facts.
[`JudgmentSystem.solve`][quivers.structural.theories.judgments.JudgmentSystem.solve] yields every derivation
of a goal, and [`JudgmentSystem.infer`][quivers.structural.theories.judgments.JudgmentSystem.infer] the outputs
of each. The [generated QVR member](../reference/qvr/object-languages.md#judgments) `J.infer`
returns the output of the first derivation in rule order, provided that the derivation
determines the output. The member `J.check` succeeds if any derivation yields the stated
output. When no derivation exists, inference reports the failure that got furthest.
The search ranks failed attempts by the kind of constraint that failed and by depth, and reports the
unsolvable constraint, such as `cannot unify Base('o') with Base('nat')`, with the goal it arose in.

For the simply typed fragment shown above, inference agrees with [algorithm W](https://en.wikipedia.org/wiki/Hindley%E2%80%93Milner_type_system#Algorithm_W) on every closed
well-typed term, which the test suite checks differentially on seeded random terms.

## 4. Judgments as deductions

A judgment is a deduction in the sense of [Weighted deduction](grammar.md): its items are judgment
instances, its rules are the declared rules, and its [least fixed point](https://en.wikipedia.org/wiki/Least_fixed_point) in the Boolean semiring is
derivability. [`JudgmentSystem.chart`][quivers.structural.theories.judgments.JudgmentSystem.chart] builds the
derivation hypergraph of a goal and evaluates it with the agenda engine of the deduction runtime, so a
judgment runs on the same chart as a grammar, under any chart semiring. With rule weights declared by
the pragma `#[weight=w]`, the log-probability semiring gives the total weight of a goal's derivations
and thus a distribution over typings; the Boolean semiring gives derivability, and the [Viterbi](https://en.wikipedia.org/wiki/Viterbi_algorithm)
semiring the best derivation. No second chart implementation is involved.

## 5. Static discharge of a lexicon

The option `[lexicon=G]` on a typing judgment of the form $J(\Gamma, t, A)$ names a deduction $G$ whose
lexicon holds terms of the syntax. At compile time each lexical entry's logical form is read as a
closed term and typed in the empty context. An entry whose logical form has no derivation fails
`qvr check` at the entry, with the constraint that could not be solved, so an ill-typed lexical entry
is rejected before any sentence is parsed.
This check requires an explicit logical form for each entry. A named entry in a category-only
deduction can omit its form when a [proof interpretation](../guides/deduction.md#reindexed-proof-interpretations)
builds its meaning separately.

## 6. Guarantees and limits

The search is sound: every derivation it returns is a derivation of the declared rules. It is complete
for well-moded rules whose search terminates, which holds when each premise's scoped input is a proper
subterm of the conclusion's, as in the syntax-directed rules above. A rule set that is not syntax
directed in this sense may search without end; the search bounds its depth and reports the bound.
Higher-order unification outside the pattern fragment is undecidable in general, and a constraint
outside the fragment is refused rather than approximated.
