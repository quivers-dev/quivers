# Rule presentations

A [`RulePresentation`][quivers.qiec.rules.RulePresentation] states a deduction system as QIEC
declarations. A judgment form ([`JudgmentDecl`][quivers.qiec.rules.JudgmentDecl]) is an indexed
family, and a judgment ([`Judgment`][quivers.qiec.rules.Judgment]) is an application of the family
to index arguments. A [`Rule`][quivers.qiec.rules.Rule] is a constructor of its conclusion's family:
its telescope holds its typed schematic variables, its fields are its premise judgments in order
followed by the values it carries, and it may have a side condition, which is a checked QIEC
computation, and a weight parameter. An [`AxiomSlot`][quivers.qiec.rules.AxiomSlot] is a rule with
no premises that is filled at run time, and every input is an
[`AxiomOccurrence`][quivers.qiec.rules.AxiomOccurrence] with its own identity, so two equal inputs
are two axioms.

Proofs are therefore an [inductive family](https://en.wikipedia.org/wiki/Intuitionistic_type_theory#Inductive_types),
and the checker that checks every QIEC declaration checks the presentation:
[`declarations`][quivers.qiec.rules.RulePresentation.declarations] lowers it to families and
constructors, and construction runs [`validate_module`][quivers.qiec.module.validate_module] on the
result. The presentation adds only what the checker cannot see: every variable of a conclusion and
of a side condition is bound by the premises, and every premise pattern can be matched from left to
right without search.

## Semantics

For input occurrences $A_j$ the derivations of a judgment $j$ are the
[initial algebra](https://en.wikipedia.org/wiki/Initial_algebra) of the
[polynomial functor](https://ncatlab.org/nlab/show/polynomial+functor)

$$
(F_A X)_j = A_j + \coprod_{r : (j_1, \dots, j_n) \to j} \prod_{k=1}^{n} X_{j_k},
$$

and a [`HostInterpretation`][quivers.qiec.rules.HostInterpretation], which gives an operation for
each rule and slot, folds a [`Derivation`][quivers.qiec.rules.Derivation] by the unique map out of
it. A derivation is a proof of an [`Item`][quivers.qiec.rules.Item], not the item: one item can have
many derivations, and a nonlinear function of an aggregate over an item's derivations is not in
general a function of the derivations.

A host interpretation is an algebra of the signature functor $F_A$: a carrier per judgment and an
operation per rule. It is neither a weight algebra of [`quivers.core`](../core/algebras.md) (a semiring of
weights, with laws) nor an Eilenberg-Moore algebra of a [monad](https://ncatlab.org/nlab/show/monad) in [`quivers.monadic`](../monadic/algebras.md);
a weight algebra interprets the rules only through the weights of their applications.

## The reference interpretation

[`ReferenceInterpretation`][quivers.qiec.rules.ReferenceInterpretation] grounds every rule against
every derived item, lists every derivation of a goal, and computes an observable by its definition,
$\sum_d w(d)\, h(\mathrm{fold}(d))$. It is an oracle for small systems. Its cost is exponential in
general, and executors are planned from the presentation's analysis instead.

[`closed_derivation_value`][quivers.qiec.rules.closed_derivation_value] makes
an ordinary QIEC constructor value from a closed derivation of an unconditional
presentation without proof equations. The value has the proved judgment's
indexed family type, so a checked computation can take it as an argument. The
caller retains the derivation's occurrence identities and weights separately.
For instance, an expectation of a nonlinear proof encoding applies the
encoding to each proof in the declared support before taking the weighted sum.

## Analysis

[`analysis`][quivers.qiec.rules.RulePresentation.analysis] holds what a plan needs: sizes, the
strongly connected components of the dependency graph of judgment forms, whether each cyclic
component is linear, and the variables each rule's join is on.
[`recursion`][quivers.qiec.rules.PresentationAnalysis.recursion] reads the weakest
[recursion contract](contracts.md#recursion) the family graph guarantees. The family graph
over-approximates the derived hypergraph: span rules are cyclic as families and acyclic as items,
and detecting that needs a measure on the indices, which the analysis does not yet compute.

## Structural signatures

[`presentation_of`][quivers.qiec.rules.presentation_of] gives the presentation of a structural
[`Signature`][quivers.structural.Signature]: each object sort is a judgment form, a constructor is a
rule with no side condition whose object arguments are premises and whose data and index arguments
are values, and a binder is a rule whose scoped arguments are premises with the bound variables as
hypotheses. A signature builds each of its name-keyed tables once, so folding a term costs the size
of the term.

## Deductions and rule schemata

A `deduction` declaration is read once into its presentation, which the compiled
[`DeductionSystem`][quivers.stochastic.agenda.DeductionSystem] keeps as `presentation`. A slot
that holds a chart position is a natural number, and every other argument is a term of one closed
sort, `Term`, whose constructors are the atoms and applied symbols the declaration writes. A
deduction `T -> T` derives terms, so every item whose head holds no position, such as `X/Y` or an
atom, is an instance of one judgment form whose argument is the term, and a variable that is an
item is the same variable wherever it occurs inside a term. An item whose head holds positions,
such as a lexicon's `span(i, j, c)`, is a judgment form of its own. Each sequent is a rule, and
each kind of input is an axiom slot. The
agenda's [`InferenceRule`][quivers.stochastic.agenda.InferenceRule] patterns and the reference
machine's computations are both derived from these rules, so a pattern is read from the source in
one place. A learnable rule's weight is a parameter named by the deduction and the rule.
Judgments partition by form, so a premise or conclusion that is a bare variable, and does not
occur inside a term, ranges over the term form and every form that holds positions: the rule is the
family of its instances, one per choice of a form for each such variable, which becomes the term
itself or the form's head applied to fresh variables (positions where the form has them). One
variable takes one form wherever it occurs, and every instance keeps the rule's weight parameter.
A bare numeral is likewise a term or the position of a form of a single position slot.
[`schema_presentation`][quivers.stochastic.schema.schema_presentation] gives the presentation of a
rule schema instantiated over a category system: one `span` judgment, and one rule per ground
binary or unary instance.

## Contexts and open derivations

An [`OpenDerivation`][quivers.qiec.rules.OpenDerivation] derives an item from a context of
hypotheses. Its [`Hole`][quivers.qiec.rules.Hole]s refer to the context by [de Bruijn index](https://en.wikipedia.org/wiki/De_Bruijn_index),
counted from the last (innermost) hypothesis. A [`Premise`][quivers.qiec.rules.Premise] declares
where its hypotheses go: its `before` block at the left of the enclosing context and its `after`
block at the right, so it is derived in `before + context + after`
([`extend_context`][quivers.qiec.rules.extend_context] is the one place this is decided). In an
ordered context the side matters. Open derivations are the arrows of the free colored nonsymmetric
[multicategory](https://ncatlab.org/nlab/show/multicategory) of the presentation:
[`identity_derivation`][quivers.qiec.rules.identity_derivation] is the identity, and
[`compose_derivations`][quivers.qiec.rules.compose_derivations] plugs a derivation into each
hypothesis in order and concatenates their contexts. Composition is associative and unital, and
an interpretation is a functor out of the multicategory: folding a composite equals folding the
outer derivation at the folds of its arguments. Both laws are checked.

A [`ContextStructure`][quivers.qiec.rules.ContextStructure] declares which structural rules a
presentation's contexts admit: exchange (uses out of order), weakening (a hypothesis unused) and
contraction (one used twice). [`ORDERED`][quivers.qiec.rules.ORDERED] admits none and is the
default, so nothing is inferred from how a context is stored;
[`LINEAR`][quivers.qiec.rules.LINEAR], [`AFFINE`][quivers.qiec.rules.AFFINE],
[`RELEVANT`][quivers.qiec.rules.RELEVANT] and [`CARTESIAN`][quivers.qiec.rules.CARTESIAN] admit
more. [`required_structure`][quivers.qiec.rules.required_structure] reads which rules a derivation
uses, scope by scope, and [`check_structure`][quivers.qiec.rules.check_structure] refuses a use the
presentation does not admit, such as a permutation in an ordered context.
[`rename_hypotheses`][quivers.qiec.rules.rename_hypotheses] moves hypotheses to new positions,
which is how exchange, weakening and contraction are written, and
[`substitute_hypotheses`][quivers.qiec.rules.substitute_hypotheses] replaces every hypothesis by a
derivation in one shared context.

The [Lambek calculus](https://doi.org/10.2307/2310058) is the example. Its slash eliminations are ordinary rules, and its
introductions are premises with one hypothesis: on the right for `a / b`, on the left for
`b \ a`. With [`ORDERED`][quivers.qiec.rules.ORDERED] structure exactly the planar derivations
are admitted: type raising `np |- s / (np \ s)` and `np |- (s / np) \ s` and composition
`s / np, np / n |- s / n` pass the QIEC checker and the structure check, and an independent
cut-free sequent search proves their sequents. `np |- s / (s / np)` needs its hypotheses out of
order; it is refused in an ordered context, admitted in a linear one, and provable only with
permutation. Swapping a left introduction for a right one is refused by the checker, so the two
slashes are not interchangeable.

An interpretation is context indexed: a premise with hypotheses reaches its rule's operation as a
[`Scoped`][quivers.qiec.rules.Scoped] function of the hypotheses' values (the left block, then the
right block), so a binder decides what
its variables stand for, and [`fold_open`][quivers.qiec.rules.HostInterpretation.fold_open] folds an
open derivation at values of its context.

### Checked right-scoped folds

[`scoped_proof_types`][quivers.qiec.scoped_proof_types] derives checked QIEC proof and
environment types from an unconditional, unindexed Cartesian presentation. The
presentation explicitly grants exchange, weakening, and contraction. The adapter admits
right-scoped hypotheses and requires a closed semantic carrier per judgment when interpreting
a proof. A structural signature can use the existing [`presentation_of`][quivers.qiec.rules.presentation_of]
and [`term_derivation`][quivers.qiec.rules.term_derivation] adapters. Set the Cartesian
permissions on that presentation explicitly before preparing the scoped types.

An environment extends a context with a nominal frame that carries the previous environment
and the value of the newest hypothesis. A proof that refers to a hypothesis carries a checked
witness of its exact position in that environment. Induction on the witness shows that lookup
returns the newest value for the innermost reference and visits one preceding frame for each
position it passes. Each premise's context is computed by extending its parent's context in
the order the rule declares. Proof constructors and their stable identities are
shared across choices of semantic carriers. [`ScopedProofTypes.value`][quivers.qiec.ScopedProofTypes.value]
checks an open derivation and retains the original input occurrence identities.

[`scoped_proof_fold`][quivers.qiec.scoped_proof_fold] fixes the carriers and closed effect
rows for an interpretation. [`ScopedProofFold.operation_parameters`][quivers.qiec.ScopedProofFold.operation_parameters]
gives the typed arguments of each rule operation at an arbitrary environment type. Eager
premises run in written order. A scoped premise gives the operation a pair of its child proof
and captured environment. [`ScopedProofFold.applications`][quivers.qiec.ScopedProofFold.applications]
supplies the named computation that takes that pair and one value per introduced hypothesis.
Each application extends the captured environment in order and evaluates the child once.
Treating scoped arguments as functions of their hypotheses requires actions to consume them
through these applications. An action can also inspect the proof in the pair as a proof
observer, so extensional equations are an additional obligation on such actions.

[`ScopedProofFold.assemble`][quivers.qiec.ScopedProofFold.assemble] combines the operations
with the generated folds and checks the module. The resulting computations serialize and
run on the native QIEC evaluator. Applying a scoped argument repeatedly runs its effects
at the corresponding dynamic addresses. Skipping the argument skips those effects.
Applications descend into strict proof subtrees. On finite proofs they terminate when each
operation uses its supplied arguments finitely and terminates apart from these calls.
The adapter checks scope and effect types. Ordered and left-scoped presentations,
term-dependent judgments, and preservation of proof equations require a separate contract.

An authored scoped interpretation can supply one closed lexical row using
`effects=[instance, ...]` for a signature with several object sorts.
Each judgment's generated fold must have exactly that residual row.
Eager premises and scoped applications invoke the fold of the premise's
nominal judgment. Two names for instances of one interface remain
distinct in those folds and in the schema's effect requirements.

`carriers=by_judgment` assigns a closed type to each judgment from its
named rule operations. The interpretation's codomain gives the root
carrier. Every other judgment needs a rule whose operation returns its
carrier, and every operation concluding that judgment must agree on
the same type. These result types are closed independently of the ambient
context binder. A frame for a bound judgment stores that judgment's carrier, so
a scoped premise can read a nominal data value even when its own fold
returns `Real`. An interpretation without this option supplies its
codomain as the common carrier.

A `ModelSchema` exposes the selected program’s checked
[`ScopedInterpretationBinding`][quivers.qiec.ScopedInterpretationBinding] records through
`scoped_interpretations`. Reachability follows ordinary calls and calls made in installed
authored handler clauses. Each binding retains the original rule presentation, the
assignment of rules to operation identities, the root computation, the carriers, and the
named instances required by its effect rows. The binding can be serialized alongside the
executable QIEC module. Its [`validate`][quivers.qiec.ScopedInterpretationBinding.validate]
method rechecks the executable declarations before using a restored binding. The
companion has its own wire record and describes the scope and effect contract.
It carries no claims about preservation of proof equations. Its reconstruction
checks the generated environment and fold against the checked computations,
including premise order and the named effect instances.

For the scope comparison, let $\rho$ map hypothesis positions in a context
$\Gamma$ to positions of the same judgment in $\Delta$. Each renamed
hypothesis reads the same value at a valuation $v$ of $\Delta$ as the
original reads at $v\circ\rho$. Lookup follows the membership witness, and
crossing a binder extends $\rho$ by the identity on the newly introduced
positions. The same argument covers substituting a hypothesis by a reference
to another position. It extends to result equality for total pure rule
operations that consume scoped arguments through application. An operation
that inspects proof syntax may distinguish the proofs. This comparison
does not license precomputing a replacement with effects or erasing,
duplicating, or permuting its requests.

For $J$ judgment forms, the membership declarations contain $J(J+1)$ constructors, each with
$J$ uniform carrier types. Each concrete hypothesis reference at depth $d$ adds $d+1$
membership nodes. Lowering also visits all rule nodes and their ordered premise fields once,
sharing context tails in memory. Validation and serialization additionally process the
written type arguments and the nested context types. These folds consume the supplied proofs.
A deduction executor can still use a packed aggregate when its observable and algebra admit
a more efficient computation.

### Closed lexical interpretation contracts

A `ModelSchema` also exposes the reachable
[`ClosedInterpretationBinding`][quivers.qiec.ClosedInterpretationBinding]
records through `closed_interpretations`. A binding retains the lexical
proof presentation’s nominal rules and axioms, the operation assigned to
each constructor, and the carrier over the judgment’s declared indices.
It also gives the closed effect row and the lexical identity of each
required instance. Reachability includes calls made in installed authored
handlers. Source lowering records the companions while it builds the
ordinary folds, so model binding can reuse them when the source is unchanged.
The companion holds the existing immutable presentation and adds one
assignment per constructor and one identity per required instance. Schema
selection walks the checked call and handler graph once, independent of the
number and size of proofs the program subsequently interprets.

A companion has a standalone codec. Validation reconstructs the indexed
case and compares the whole fold declaration, including its ordered rule
calls and specialized result type. If the executable also has a packed
query for the same presentation, validation compares the whole qualified
presentation. A normalized lexical query may replace source rule weights
with its own ordered production addresses. Validation checks each address
against the owning presentation and rule position, and checks that any
source parameter belongs to its own rule. A program that folds
an explicitly supplied proof may have no such query. Its checked proof
constructors and fold then establish the shape of the interpretation, while
the interpretation makes no claim about weighted search or theory equations.

A packed Boolean query reaches the same ordinary interpretation through
its truth table. The schema's `packed_interpretations` contains a
[packed companion][quivers.qiec.PackedBooleanInterpretationBinding] for each
reached invocation and retains the corresponding ordinary companion in
`closed_interpretations`. The check reconstructs the ordered calls with
their actual nominal operations and literal inputs. It checks that the
native query uses the original table, sentence, and normalization mode
from the wrapper. Compiler validation shares the executable indexes across
companions, and inference runs use the already checked declarations.

::: quivers.qiec._packed_boolean_interpretation.PackedBooleanInterpretationBinding

### Handling a prefixed chart proof

A category prefix can be retained in a lexical proof's indices. In the
example below, `parse_proofs` returns an `unprefix` proof whose child has
category `Wrap(S)`. The authored case passes just that child to a handler
around its interpretation. The handler answers the two lexical reads in
premise order. The earlier exterior read uses the enclosing handler of
the same instance.

The proof is data. The named helper runs its fold under the handler.
An ordinary interpretation rule action receives the already interpreted
premise values. Placing a handler in that action leaves the earlier premise
effects outside its scope.

<!-- python: run -->
```python
from quivers.dsl import loads
from quivers.qiec import run_program

source = """
import std.semiring

object Token : FinSet 2
object Result : Real 1

deduction Prefix[S = std.semiring.LogProb] : Token -> Token [start=S]
    atoms span, A, B, S, Wrap, lex
    rule combine : span(I, K, Wrap(A), lex), span(K, J, Wrap(B), lex) |- span(I, J, Wrap(S), lex)
    rule unprefix : span(I, J, Wrap(S), lex) |- span(I, J, S, lex)
    lexicon
        "x" : Wrap(A) = lex
        "y" : Wrap(B) = lex

effect Inspect
    read : Unit -> Real

instance cell : Inspect
instance random : Random

handler read_env for Inspect : Real -> Real with (setting : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    read resumes 1 =>
        resume(setting)

interpret meaning : Prefix -> Real
    rule combine = combine_meanings
    rule unprefix = preserve
    axiom span = read_token

define combine_meanings(left : Real, right : Real) : Real !{} =
    return left + 2.0 * right

define preserve(value : Real) : Real !{} =
    return value

define read_token(token : String) : Real !{cell, random} =
    let setting <- perform cell.read()
    if token == "x" then
        let bit <- perform random.sample[Bool](site("lexical"), Bernoulli(probs=setting))
        return setting + real(bit)
    else
        return setting + 1.0

define reflect_child[a : Nat, b : Nat](child : Prefix.SpanProof(a, b, Wrap(S), lex), inside : Real) : Real !{random} =
    handle cell with read_env(inside) in
        meaning[a, b, Wrap(S), lex](child)

define reflect[i : Nat, j : Nat, c : Prefix.Term, f : Prefix.Term](proof : Prefix.SpanProof(i, j, c, f), inside : Real) : Real !{cell, random} =
    let exterior <- perform cell.read()
    case proof motive (start : Nat, end : Nat, category : Prefix.Term, form : Prefix.Term) => Real
        Prefix.rule_unprefix[a, b](child) =>
            let first <- reflect_child[a, b](child, inside)
            let second = first
            return 10.0 * exterior + first + 1.0 - (first - second) * (first - second)
        Prefix.rule_combine[a, mid, b](left, right) =>
            return 0.0
        Prefix.axiom_span[a, b, cat, lf](token) =>
            return 0.0

define close_rows(rows : Prefix.Proofs, inside : Real) : Real !{cell, random} =
    case rows motive => Real
        Prefix.proof_end =>
            return 0.0
        Prefix.proof_entry[i, j, category, form](proof, weight, tail) =>
            reflect[i, j, category, form](proof, inside)

define collect(rows : Prefix.Proofs, inside : Real, outside : Real) : Real !{random} =
    handle cell with read_env(outside) in
        close_rows(rows, inside)

program read_prefix(inside : Real, outside : Real) : Token -> Result
    let proofs = parse_proofs(Prefix, sentence, 1)
    let result <- collect(proofs, inside, outside)
    return result

export read_prefix
"""
module = loads(source).qiec
assert module is not None
result = run_program(
    module, "read_prefix",
    data={"sentence": ("x", "y"), "inside": 0.25, "outside": 4.0},
    sites={"lexical": False},
)
assert float(result.value) == 43.75
```

The two inner reads use the setting $a$ with $0<a<1$. The first also draws
$B\sim\mathrm{Bernoulli}(a)$, so its parent's value is $3a+2+B$.
The second binding in `reflect` copies that value. With exterior
setting $b$, the expected program return is $10b+4a+3$. Calling the
same effectful child again would make a second draw and decrease the
expectation by $2a(1-a)$.

### Selecting a pre-fold action

An ordinary lexical interpretation can name one unary prefix-removal rule
with `pre_fold=rule(prefix, instance, handler)`. The rule keeps the span
and form indices, and its child's category differs from the conclusion by
the named prefix. Its action takes the original typed child proof. The
action installs the named handler on the named instance around one call
of the same interpretation on that child.

This version fixes the inner setting at 0.25. The caller passes the
`unprefix` proof directly to `meaning`, and the selected action installs
the handler before interpreting the child.

```qvr
import std.semiring

object Token : FinSet 2
object Result : Real 1

deduction Prefix[S = std.semiring.LogProb] : Token -> Token [start=S]
    atoms span, A, B, S, Wrap, lex
    rule combine : span(I, K, Wrap(A), lex), span(K, J, Wrap(B), lex) |- span(I, J, Wrap(S), lex)
    rule unprefix : span(I, J, Wrap(S), lex) |- span(I, J, S, lex)
    lexicon
        "x" : Wrap(A) = lex
        "y" : Wrap(B) = lex

effect Inspect
    read : Unit -> Real

instance cell : Inspect
instance random : Random

handler read_env for Inspect : Real -> Real with (setting : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    read resumes 1 =>
        resume(setting)

interpret meaning [pre_fold=unprefix(Wrap, cell, read_env)] : Prefix -> Real
    rule combine = combine_meanings
    rule unprefix = close_meaning
    axiom span = read_token

define combine_meanings(left : Real, right : Real) : Real !{} =
    return left + 2.0 * right

define read_token(token : String) : Real !{cell, random} =
    let setting <- perform cell.read()
    if token == "x" then
        let bit <- perform random.sample[Bool](site("lexical"), Bernoulli(probs=setting))
        return setting + real(bit)
    else
        return setting + 1.0

define close_meaning[a : Nat, b : Nat](child : Prefix.SpanProof(a, b, Wrap(S), lex)) : Real !{random} =
    handle cell with read_env(0.25) in
        meaning[a, b, Wrap(S), lex](child)

define collect(rows : Prefix.Proofs, outside : Real) : Real !{random} =
    handle cell with read_env(outside) in
        case rows motive => Real
            Prefix.proof_end =>
                return 0.0
            Prefix.proof_entry[i, j, category, form](proof, weight, tail) =>
                let exterior <- perform cell.read()
                let first <- meaning[i, j, category, form](proof)
                return 10.0 * exterior + first + 1.0

program read_prefix(outside : Real) : Token -> Result
    let proofs = parse_proofs(Prefix, sentence, 1)
    let result <- collect(proofs, outside)
    return result

export read_prefix
```

This form checks literal handler arguments, total coverage, one tail
resumption per clause, and an identity return. The scope removes only the
declared lexical instance from the action's row. The generic fold retains
the union of the rows of its reachable constructors. Its checked companion
retains the chosen rule, effect instance, and handler identities. It
rechecks the unchanged child call when restored.

### Binding a value across two lexical premises

The same declaration accepts a contiguous binary rule that removes
the named prefix from its right premise and preserves the result form. For
instance, `pre_fold=combine(Wrap, cell, thread)` can interpret a rule
with premises `span(I,K,Intro,lex)` and `span(K,J,Wrap(S),lex)` and
conclusion `span(I,J,S,lex)`.

The action takes the left premise's interpreted value followed by the
unchanged indexed proof for the right premise. The fold evaluates the
left premise once. The action installs the named handler with that
value as its only argument and interprets the right proof once inside
the installation. The right premise's requests reach that handler.
Requests before the installation and after its return keep their
enclosing scope. The unary form continues to use literal handler
arguments.

The checked companion reconstructs both calls and verifies the exact
handler and instance identities. A copied result can be read more than
once, while reinterpreting an effectful premise would execute its
requests again. The existing packed-proof provider is available on the
native execution path.

## Binding

Terms of a structural signature use de Bruijn indices.
[`Substitution`][quivers.structural.Substitution] is a simultaneous substitution: the innermost
variables go to replacements and the rest are shifted. [`substitute`][quivers.structural.substitute]
applies it under binders by lifting it, so no replacement is captured, and
[`then`][quivers.structural.signature.Substitution.then] composes two of them. The identity, composition and
renaming laws are checked, and substitution agrees with textbook [capture-avoiding substitution](https://en.wikipedia.org/wiki/Lambda_calculus_definition#Substitution) on
named terms. [`term_derivation`][quivers.qiec.rules.term_derivation] reads a term as an open
derivation whose holes are its free variables, and substitution of terms corresponds to
substitution of derivations.

## Checking derivations

[`check_derivation`][quivers.qiec.rules.check_derivation] checks a derivation with the QIEC checker:
each node becomes a constructor value of its rule with the rule's telescope instantiated at the
node's binding, and each hypothesis a local of its item's type. A premise with hypotheses is
checked in the context extended by them, since QIEC has no function values; in its parent it
stands for a local of its type.

## Equations

A presentation states the [`Equation`][quivers.qiec.rules.Equation]s between open derivations it
intends an interpretation to preserve. [`check_equation`][quivers.qiec.rules.check_equation] folds
both sides at given values of the context. It returns a [tested](contracts.md#law-claims) claim,
since finitely many cases can refute preservation and cannot establish it, and raises
[`EquationFails`][quivers.qiec.rules.EquationFails] at a counterexample. A proved or decided claim
needs an argument or a decision procedure. Storing contexts as tuples licenses no equation:
exchange, weakening and contraction hold only when the structure declares them.

## Cost

[`PRESENTATION_WORK`][quivers.qiec.rules.PRESENTATION_WORK] counts construction and an unscoped
closed fold separately. Let $P$ count the words in the presentation and its lowered declarations
by occurrence. A premise with an empty index tuple, each binder hypothesis, and each axiom value
field contributes to $P$. Assume names and scalar indices fit in words and that hash-table
lookups take expected time after accounting for structural keys. Pattern validation scans each
constructor occurrence in argument order. The scan checks all summands of an index sum against
the incoming binding before adding any new names from that sum. Lowering and indexing scan the
declarations, and analysis also sorts the lists of shared variables. With $V$ for the time and
$W$ for the storage of the existing model and QIEC validators and the resolved registry, the
construction bound is $O(1+P\log(1+P)+V)$ time and $O(1+P+W)$ space. Construction checks the
lowered declarations. First use resolves and caches the registry and indexes. Subsequent folds
reuse them. Optimality of these bounds remains open.

Matching reads the pattern and may compare a previously bound argument with a new ground term.
If the pattern has $M$ nodes and those comparisons inspect $E$ ground nodes in total, matching
takes expected $O(M+E)$ time. An interning lookup hashes the supplied ground arguments and can
also compare them structurally. A returned item reuses its own cached hash after its first use
as a key. Encoding expands the serialized fields by occurrence. For a wire representation of
$S$ words, encoding uses $O(S)$ time and space with bounded-size JSON object wrappers. Decoding
also runs the constructors' validators, including the presentation check.

A fold of a supplied unscoped proof with $N$ nodes and $B$ total binding entries uses
$O(N+B)$ traversal work and space, counting each premise occurrence once. This bound assumes
bounded scalar rule and axiom operations. If their first-order reverse rules and saved values
also use bounded work and space per occurrence, one forward and reverse pass takes $O(N+B)$
work and space at each refit. A scoped fold additionally pays for ground hypotheses, context
extension, and each application of a suspended premise. Renaming walks the supplied derivation.
Substitution also walks each replacement that needs to shift under a binder, once per use that
requires the shift. Its work depends on these visited occurrences, the total context entries
compared or copied, and the sizes of the ground hypotheses and newly built records. A replacement
that is inserted unchanged can share its object. A later fold or serialization still sees every
occurrence.

## Extension points

Joint outputs (a rule with several conclusions), negative premises, and coinductive or productive
interpretations are not part of this presentation. A joint output can be stated today as a product
judgment form; negative premises need a stratification that a plan would check; a productive
interpretation needs a final coalgebra in place of the initial algebra. None is claimed, and no
greatest generality is claimed for the presentation.

::: quivers.qiec.rules
