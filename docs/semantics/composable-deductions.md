# Composable deductions and rule schemata

A deduction assembled from signatures, lexicon modules, and rule schemata denotes the
[weighted deduction](grammar.md) obtained by composing their declarations. The
[composable deductions reference](../reference/qvr/composable-deductions.md) gives the
source forms. The semantics below specifies which declarations those forms contribute
to the composite.

A [reindexed interpretation](../developer/reindexed-proof-interpretations.md)
pulls back a target carrier along a checked map on category indices. Rule
operations form an algebra on that carrier, and the fold of an input
derivation evaluates the operations at its mapped indices. Proof search
and weights continue to use the source presentation. Thus two source
categories with an equal image still have their own source judgments.

## 1. Deductions as presentations

A deduction's rules present a
[polynomial functor](https://ncatlab.org/nlab/show/polynomial+functor) over its judgments: a rule
with premises $p_1, \dots, p_k$ and conclusion $c$ contributes the term
$c \leftarrow p_1 \times \dots \times p_k$, and the rules together are the sum of their terms. The
chart is the [least weighted fixed point](https://en.wikipedia.org/wiki/Least_fixed_point) of that functor, the [initial algebra](https://ncatlab.org/nlab/show/initial+algebra+of+an+endofunctor) of the presentation
over the [semiring](https://en.wikipedia.org/wiki/Semiring) the deduction declares. Two consequences are used in the sections below. First, adding rules
adds terms, so a deduction with the rules of $S$ and the rules of $T$ is the sum
$P_S + P_T$ of their presentations. Second, an algebra of a sum on a carrier is exactly a pair of
algebras on that carrier, one for each summand, so the copaired folds of
section 6 are well defined.

## 2. Composition by origin

Each declaration contributes atoms, item constructors, binder constructors, and rules, each tagged by its *origin*,
the declaration that introduces it: a deduction signature, a lexicon module, or the deduction
itself. A deduction $G$ that extends signatures $S_1, \dots, S_n$ and takes lexicon modules
$L_1, \dots, L_m$ denotes the [colimit](https://ncatlab.org/nlab/show/colimit) of the diagram of inclusions among its parts, where $S_i$
includes every signature it extends. Because every inclusion maps a tagged element to the same
tagged element, the colimit is the union of the parts in which two elements are identified
exactly when they have one origin. A signature reached along two paths is therefore contributed
once.

Names play no part in this identification. Two elements of different origins that share a
spelling are two atoms of the colimit, and the item family of $G$ identifies its constructors by
spelling, so the colimit has no faithful item family; composition refuses it rather than renaming
one of them. The refusal identifies both declarations. Rules are treated alike.

An explicit item constructor fixes the arity and the types of its fields in
the generated item family. Its declaration contributes even if every occurrence
of the constructor is in a fact provided at run time.

A deduction with declared sorts presents a many-sorted signature $(\{\mathrm{Item}\} \cup D, \Omega)$:
$D$ is the set of its declared sorts, and each constructor in $\Omega$ has a sort for each field and
for its result. The generated families are the carriers of the initial algebra, $G.s$ for each sort
$s$, defined by simultaneous induction. A sort has an origin as a constructor
does, so the colimit identifies sorts by origin and is refused when two origins share a name.
Patterns are typed over the same signature: a rule assigns each of its variables one sort, and a
constructor's name denotes that constructor at its own sort only. A deduction without declared sorts
is the case $D = \varnothing$.

A lexicon module $L$ is typed against a signature $S$: every atom of every category of an entry
of $L$ is an atom whose origin is $S$ or a signature $S$ includes. A deduction takes $L$ only if
it includes $S$. The entries of $L$ are then axioms over $S$'s language, and the atoms $L$
declares are logical-form constants of origin $L$.

The composed deduction keeps $G$'s header. Its atoms are listed signatures first (bases before
extensions, each in declaration order), then lexicon modules in the order named, then $G$'s own;
its rules likewise; its lexicon is the entries of the lexicon modules in order, then $G$'s inline
entries. Every engine runs this deduction, so a composed deduction and the monolithic deduction
with the same atoms, rules, and entries have the same charts and weights.

## 3. Rule schemata

A schema $r$ with parameters $x_1 : D_1, \dots, x_k : D_k$ is a family of rules indexed by the
assignments $D = D_1 \times \dots \times D_k$, where $\mathrm{Bool} = \{\mathit{false},
\mathit{true}\}$, an index sort with nullary constructors is the set of its constructors, and
$\mathrm{Nat}$ is cut down to $\{0, \dots, b\}$ by a bound the instantiation states. A
`rules r[c] where w` line denotes the subset $D_{c,w} \subseteq D$ of assignments satisfying the
constraints, and contributes the sum of the instances,

$$P_{r[c] \text{ where } w} = \sum_{a \in D_{c,w}} P_{r[a]},$$

so each instance takes part in the chart exactly as a hand-written rule would. The instance
$r[a]$ substitutes $a$ into the patterns: a value of an index sort is the atom of the same
spelling, and the slash spine is defined by recursion on its length,

$$\mathrm{spine}(Y, e, Z, 0) = Y, \qquad
\mathrm{spine}(Y, e, Z, n + 1) = e(\mathrm{spine}(Y, e, Z, n), Z_{n+1}),$$

with $Z_1, \dots, Z_n$ fresh variables shared by every spine over $Z$ in the rule. For CCG, the
forward schema at $n = 0$ is application, at $n = 1$ harmonic or crossed composition according
to $e$, and at $n = 2$ generalized composition of degree two [@steedman2000syntactic].

A sum is not idempotent: $P + P$ counts every derivation by $P$ twice. Two instances of one
schema that are the same rule up to the names of their variables, such as the forward schema at
$n = 0$ for either slash, are therefore refused, and the instantiation must exclude one.

The constraints may also equate terms over the variables $V$ of the schema. At an assignment $a$
they reduce to a disjunction $E_1 \lor \dots \lor E_m$ of finite sets of equations. Let $\sigma_i$
be a most general unifier of $E_i$ in the free algebra of terms [@baader2001unification], with the
solved variables replaced by terms over the others. The instances at $a$ are then the rules
$r[a]\sigma_i$ for the solvable $E_i$. A ground instance $r[a]\theta$ satisfies $E_i$ exactly when
$\theta$ factors through $\sigma_i$, so the rules $r[a]\sigma_i$ have exactly the ground instances of
$r[a]$ that satisfy the constraints. The sum counts each once when no two $\sigma_i$ have a common
instance. The compiler establishes this by unifying $E_i \cup E_j$ for each pair. If the union is
unsolvable the two are disjoint; if its unifier is $\sigma_i$ then $r[a]\sigma_i$ is an instance of
$r[a]\sigma_j$ and is dropped; and otherwise the pair is refused. A negated equation
$x \neq t$ has no most general solution, so it is left to a rule's condition, which is decided on
each ground match.

## 4. Shared weights

A learnable rule reads a weight $\theta_r(\beta)$ for its non-position bindings $\beta$. A shared
weight family $F$ is instead a map $\theta_F : I \to K$ from the family's index set to the
semiring's carrier, and an instance $i$ of a schema naming `shared = F(x_{j_1}, \dots)` reads
$\theta_F(\pi(i))$, where $\pi$ projects the instance's assignment onto the indexing parameters.
Weight sharing is the reindexing of the rule weight family along $\pi$. By the chain rule the
gradient of a chart weight $Z$ with respect to one index is the sum over the instances it serves,

$$\frac{\partial Z}{\partial \theta_F(j)} = \sum_{i \,:\, \pi(i) = j}
\frac{\partial Z}{\partial \theta_i}\bigg|_{\theta_i = \theta_F(j)},$$

so every instance that fires trains the shared weight.

## 5. Items of an extension

The item family of a deduction has one constructor per atom, typed by the slots the rules give
it: a chart position or an integer is `Int`, a slot a string literal fills is a string, a slot filled by an
application of a constructor of a type a declared slot holds is that type, and anything else an
item. For a signature $S$ extended by $G$, the
constructors of $G.\mathrm{Item}$ are those of $S.\mathrm{Item}$, renamed into $G$, together with
a row $\rho$ of the constructors the other parts add: $G.\mathrm{Item} = \mathrm{Item}[S \mid
\rho]$ in the sense of extensible variants [@morris2019abstracting]. The inclusion
$\iota_G : S.\mathrm{Item} \to G.\mathrm{Item}$ sends each core constructor to its image.

The sorts of the core's slots are those $S$'s own rules fix. A slot a numeral fills is a
position, a slot an atom, an application, or a bound variable fills is an item, and so is one filled by a
variable that is itself a premise or conclusion; the relation
"a rule fills both with one variable" generates classes of slots that share a sort in every
extension, because in each extension one variable fills them all. A class with a fixed slot has
that slot's sort; every other class is *open*, and its sort is a parameter of the signature that
each extension instantiates: `span`'s positions are $\mathrm{Int}$ in a lexicalized extension and
items in one that takes its axioms as input. An atom $S$'s rules never apply has its arity and
each of its slots open in the same way.

The checker types generic code over $S$ against `Deduction extends S` once. It uses
an item family with $S$'s constructors, an abstract type for each open class, and one
unnamable constructor $\star$ for $\rho$. A case analysis must cover $\star$ with a
wildcard.

At each call, specialization replaces $\star$ with the actual row. A deduction matches
the signature when it includes $S$ and gives each of its constructors the slots
specified by $S$.

*Provided members.* A deduction $G$ that runs in a semiring instance has a semiring
$\mathrm{sem}(G) = (A_G, C_G)$, an algebra $A_G$ on a carrier type $C_G$, and generates over it
the members [`DEDUCTION_INTERFACE`][quivers.dsl.deduction_interface.DEDUCTION_INTERFACE]
states: a weight sort $W$ with $W.\mathrm{zero}, W.\mathrm{one} : W$ and
$W.\mathrm{plus}, W.\mathrm{times} : W \times W \to W$, a fact list
$\mathrm{WeightedItems} \cong \mathrm{List}(\mathrm{Item} \times W)$ with its
[catamorphism](https://en.wikipedia.org/wiki/Catamorphism)
$\mathrm{fold}_R : (1 \to R) \times (\mathrm{Item} \times W \times R \to R) \times
\mathrm{WeightedItems} \to R$, polymorphic in the carrier $R$, and pure queries
$\mathrm{goals}, \mathrm{closure} : \mathrm{WeightedItems} \to \mathrm{WeightedItems}$. At
$G$, $W$ is $C_G$ and the operations are $A_G$'s $0$, $1$, $\oplus$ and $\otimes$. A deduction
whose algebra is the Boolean one also has the witness part $\Omega$: the certificate, path and
verdict families with the queries $\mathrm{search}$ and $\mathrm{check}$. Writing
$\Sigma(S)$ for the items of `Deduction extends S` above, the two bounds are the signatures

$$
\begin{aligned}
\texttt{Deduction extends } S &= \Sigma(S) + \Pi_W, \\
\texttt{Deduction[W = } I\texttt{] extends } S &= \Sigma(S) + \Pi_W[W := C_I]
  + \Omega \text{ when } A_I \text{ is Boolean},
\end{aligned}
$$

where $\Pi_W$ is the weight and fact part over an abstract type $W$ and $\mathrm{sem}(I) =
(A_I, C_I)$. The first holds $W$ abstract, as a signature of ML holds an opaque type
specification [@macqueen1984modules]; the second makes it manifest, the sharing constraint
$W = C_I$ of a translucent signature [@harper1994type; @leroy1994manifest]. Matching is

$$
\frac{G \text{ extends } S \qquad \mathrm{sem}(G) \text{ defined}}
      {G : \texttt{Deduction extends } S}
\qquad
\frac{G : \texttt{Deduction extends } S \qquad \mathrm{sem}(G) = \mathrm{sem}(I)}
      {G : \texttt{Deduction[W = } I\texttt{] extends } S}
$$

so the constraint shares the whole semiring, algebra and carrier, and not the carrier alone: two
instances on `LogWeight`, `LogProb` and `Viterbi`, give $W$ one type and $W.\mathrm{plus}$
two meanings, log-sum-exp and maximum, and code over one is not code over the other. A deduction generic
over a semiring theory has no $\mathrm{sem}(G)$ and matches neither bound. A parameter bounded by
the second passes to code over the first, forgetting the constraint and $\Omega$; the converse is
refused, since the abstract $W$ need not be $C_I$.

Generic code is checked against the bound once. Under the first, $W$ is a fresh abstract type, so
the code holds weights as values it passes on and combines by the four operations, and its result
at $G$ is that of the same terms read in $A_G$: `two(D) = D.W.plus(D.W.one(), D.W.one())` is
$1 \oplus 1$, `true` in the Boolean algebra and $2$ in `Counting`. Under the second, $W$ is
$C_I$ and the code may use $C_I$'s own values. Specialization at $G$ sends each provided member to
$G$'s and $W$ to $C_G$. The fact queries the bound states are those of a deduction that reads its
facts alone with fixed weights; a deduction with a lexicon takes the tokens before the facts, and
one with learned weights carries its parameters' effect, so a call of such a query at either is
refused at specialization, and the bound's items remain usable at both.

*Names.* The names below a deduction $G$ fall into three namespaces: the types (the item family,
$W$, the fact list and the witness families), the handlers, and the values. The vocabulary $V$ of
$G$, its atoms, binders and item constructors, lives among the values, beside the provided values
$P$ (`closure`, `goals`, `run`, `show`, the constructors of the fact list and of the chart, and
the constructors of the outcome and proof rows). Every other value the elaboration generates is a
helper with a hidden name, $G.\$h$, which no identifier spells, so it shares no name with $V$. Each
name a program writes below $G$ is read by its position: a type position or a path below a family
reads the type namespace, and a value position reads a local binder, then a constructor (so $V$),
then a computation. Since a program reaches a member of $P$ by its name, $V \cap P = \emptyset$ is
required, and a symbol of $V$ in $P$ is refused where it is declared or applied. A symbol of $V$
named as a type, such as an atom `W` or `Certificate`, leaves the type and every member below it
in place, so under a bound every member stays in $\Pi_W$ and $\Omega$.

*Labels.* A pattern, a view's template and the image of an equation are read in the module $M$
that writes them. A label there is a variable of the template, a symbol of $V$, or a constructor
$c$ of a data type $D$ written by one of its spellings in $M$: $c$ or $D.c$ when $M$ declares $D$,
and otherwise the flat name of $c$ or of $D.c$, which name resolution gives a label written through
an import or an imported type, or the bare name of a constructor that exactly one `open` of $M$
brings into scope. The reading order is the template's variables, then $V$, then the constructors
$M$ declares, then the opened constructors, then, in a rule, a fresh variable; a bare label that
two opens bring in as different constructors is ambiguous and refused.

*Data.* A data slot holds a value of a type $D$ that is first-order data: `String`, or a family
whose constructors bind no static variables and return the family at its own parameters, with
fields that are `Int`, `String`, or such data; an object sort of a term syntax qualifies when no
constructor of the sort binds and the syntax states no equations, since its family is then free.
The values of such a $D$ are finite trees, and two items are one exactly when their trees are
equal, so the derivable items are those of the deduction in which every data constructor is an
item constructor of its own, labelled by its type. A pattern matches data by first-order
matching, and a variable filling two slots must hold one type in both. `Real` is excluded
because equality on it is not reflexive, so it cannot decide which items are one, and a type
whose equality identifies distinct trees (a syntax with equations) is excluded because the
chart keys items by their trees.

The generated chart decides this equality by recursion on the two trees: they must have one
constructor at the root, equal integers and strings, and equal subtrees, each compared at its
own type. The agenda engine instead keys an item by its rendering: the item constructor's name,
then its arguments in parentheses separated by commas, each data constructor named `KEY::NAME`
by its type's key and each string written between quotation marks with every quotation mark and
backslash in it escaped. The rendering is injective. A name contains no parenthesis or quotation
mark, a key is a type expression whose brackets balance, and a quoted string is a prefix-free
code, since its first unescaped quotation mark after the opening one ends it. Reading a rendering from the left
and splitting at the commas outside brackets, parentheses, and strings thus recovers each
argument, and with it the tree, so the two engines identify the same items.

## 6. Folds and naturality

A class derived through a [signature morphism](../reference/qvr/meta-and-deriving.md#quote), such as `Quote[T via q]`, is the fold
$\mathrm{fold}_q : \mathrm{Item} \to T$ the morphism's clauses induce, the unique algebra
morphism out of the item term algebra [@swierstra2008data; @hubers2023generic]. For an extension,
section 1 gives the algebra on $T$ as a copair: the core's algebra $q_S$ on the constructors of
$S$ and the extension's algebra $q_\rho$ on those of $\rho$, with the extension's own clause for a
core constructor, if it gives one, taking precedence. A clause refers to its constructor through a
part, and since the composite identifies a constructor by its origin (section 2), every part
reaching it, whether the part declaring it or a signature extending that part, refers to the same
constructor. Thus the algebras are keyed by origin. If the component algebras leave a
constructor uncovered, the copair is undefined and the checker rejects it.

With declared sorts the target is a family $(T_s)$ with one type per sort, and the fold is the unique
homomorphism of many-sorted algebras $\mathrm{fold}_{q,s} : G.s \to T_s$. The copair
is taken over the constructors of all sorts, the inclusion $\iota_G$ has a component
$\iota_{G,s} : S.s \to G.s$ for each sort of $S$, and the law below is one equation per sort. The
equation of a sort with no closed term holds vacuously, and no property is generated for it.

The core's fold is *natural* along the inclusion when

$$\mathrm{fold}_{q_G} \circ \iota_G = \mathrm{fold}_{q_S},$$

which holds when $q_G$ restricted to $S$'s constructors is $q_S$. The core's item family is
parameterized by the sorts of its open slot classes (section 5), and a fold reads each slot at
one type, so $S.\mathrm{Item}$ is instantiated at each sort assignment $\sigma$ its extensions
give, $S.\mathrm{Item}_\sigma$, with the core's algebra and $\iota_G : S.\mathrm{Item}_{\sigma(G)}
\to G.\mathrm{Item}$ for each extension at its own assignment. Binding items are no
exception: a bound variable is the item $\mathrm{bound}(k)$ with $k$ its
[de Bruijn index](https://en.wikipedia.org/wiki/De_Bruijn_index), the number of binders between
an occurrence and its own, so the item term algebra is first-order, alpha-equivalent terms are equal items,
$\iota_G$ keeps every number and hence every binding, and a binder's clause receives the
abstraction as its bound-variable item and its body. Each extension's law is
generated as a property over $S.\mathrm{Item}$ and checked by `qvr test`; it fails exactly when
the extension's own clause for a core constructor disagrees with the core's.

*The fold with a signature's cases.* Write $F_S$ for the functor of the constructors of $S$ whose
slots $S$ fixes, and $\mathrm{case}_S : G.\mathrm{Item} \to F_S(G.\mathrm{Item}) + G.\mathrm{Item}$
for the map that reads an item built by one of them as its fields and sends any other item to the
right. For $q : F_S(R) \to R$ and $o : G.\mathrm{Item} \to R$, `G.Item.fold.S` is the map
$f : G.\mathrm{Item} \to R$ with

$$f = [\, q \circ F_S(f),\; o \,] \circ \mathrm{case}_S,$$

unique because each field is a smaller item. Neither its type nor its equation names $\rho$, so it is
a member of the bound. It is $\mathrm{fold}_{q'}$ whenever some algebra $q'$ of $G$ agrees with $q$
on $F_S$ and returns $o$ of the item on every other constructor.

*Interpretations of a parameter's certificates.* Let $\mathrm{Slots}(G)$ be the rules, laws and
leaves of $G$, and let an interpretation over $K : \texttt{Deduction[W = } I\texttt{] extends } S$
give clauses $c$ on a set $C$ of names. It is well formed when $\mathrm{Slots}(S) \subseteq C$ and
each $c_s$ with $s \in \mathrm{Slots}(S)$ has the type $s$ offers over abstract items. At an
application it is restricted to the argument:

$$
\frac{K : B \vdash c : C \to T \qquad G : B \qquad \mathrm{Slots}(G) \subseteq C
      \qquad c_s[G/K] : s \to T \text{ for each } s \in \mathrm{Slots}(G)}
     {(\mathrm{interpret}\; c)[G/K] = \mathrm{interpret}\; c[G/K]|_{\mathrm{Slots}(G)}}
$$

The right side is the interpretation written over $G$ itself, so an application adds no meaning of
its own. If $G$ extends $G'$ and both match the bound, the fold at $G$ of a certificate whose every
step is by a rule or law of $G'$ is the fold at $G'$, because the two have the same clause at each
of its nodes.

## 7. Conservativity of an extension

A rule of $G$ may derive an item of $S$'s language that $S$'s rules do not derive from the same
axioms (composition derives `S/NP` from `Mary saw`), so a result about $S$ need not survive the
extension. Following the classification of theory inclusions ([theories](theories.md)), the
inclusion of $S$'s rules into $G$'s is

- *definitional* when $G$ adds no rules and no symbols;
- *conservative* when for every set $A$ of axioms over $S$'s language, every item over $S$'s
  language derivable from $A$ by $G$'s rules is derivable from $A$ by $S$'s;
- *neither* otherwise.

The checker establishes conservativity by a sufficient condition. If $G$ adds no rules, its rules
are $S$'s and the condition holds trivially. Otherwise it requires that every added rule's
conclusion apply a symbol outside $S$, so no added rule concludes an item of $S$'s language, and
that every rule keep each non-position premise variable in its conclusion, so no rule turns an
item mentioning such a symbol into one of $S$'s language; by induction on derivations, every
derivation of an item of $S$'s language then uses $S$'s rules only. It refutes conservativity
with a witness: a sentence over the lexical entries whose categories are in $S$'s language, on
which $G$'s chart holds an item of $S$'s language that the chart of $S$'s rules lacks. Anything
else is *undetermined*; the checker never classifies by trust, and `qvr check` reports every
extension that is not established conservative.

## 8. Structural laws

A view $v : T \to S$ into a deduction signature sends each sort of $T$ to the item sort and each
operation $f$ of $T$ to a linear template $\tau_f$, an application of an item constructor in which
each argument variable of $f$ occurs once; the template of a constant is a ground item term. Each
equation $l = r$ of $T$ and of the theories $T$
includes gives the law $\tau(l) = \tau(r)$ between item terms, which keeps the equation's name and
the theory declaring it, so two views reaching one theory along different paths contribute its
laws once (section 2). Write $E$ for the laws of a deduction and $\approx_E$ for the congruence
they generate on ground items, the closure of the laws under substitution, every position, and
both directions [@baader1998term]. The calculi NL, NLP, L, and LP of the Lambek tradition
[@lambek1958mathematics; @moortgat1997categorial] are the item sort with a binary structure
operation and no law, exchange, associativity, or both.

The laws of a deduction are those of every view on its own `extends` line and on the `extends`
line of each signature it includes, keyed by the view: a deduction $D$ including signatures
$S_1, \dots, S_k$ has $E_D = E_{\mathrm{own}} \cup \bigcup_i E_{S_i}$, a union, so a view reached
along several paths contributes once. A bound naming a signature $S$ admits only deductions
including $S$, whose laws thus contain $E_S$.

Every law must be permutative or a unit law. The sides of a *permutative* law contain the same
multiset of operations and the same multiset of variables. A *unit law* is $\tau_f(e, x) = x$ or
$\tau_f(x, e) = x$, for a binary operation $f$ and the image $e$ of a constant, the *unit*. Any other
law, such as idempotence or absorption, is refused with the property it lacks. Write $P$ for the
permutative laws and $U$ for the unit laws, so that $E = P \cup U$. The members of one class of
$\approx_P$ have one size and one multiset of leaves, so the class is finite; a class of
$\approx_E$ is infinite when $U$ is not empty.

*Units.* Orient each unit law toward its variable. Each rewriting step removes an application of an
operation, so rewriting terminates. The checker requires that it also *respects* $P$: for every
law $l = r$ of $P$ and every assignment $\sigma$ of units to some of its variables, the reduced forms
of $l\sigma$ and $r\sigma$ are $\approx_P$-equal, the other variables read as distinct leaves; and that a
left unit and a right unit of one operation are the same term, since $\tau_f(e, e')$ reduces to both.
It also requires that no proper subterm of a template, and none of a unit, be reducible or an image
that $P$ rewrites, so a reduction inside an operation's image leaves an image. The first condition
then suffices for terms in general, since reduction reads an argument only to compare it with a
unit. Rewriting is thus confluent up to $\approx_P$, every term $t$ has a reduced form
$t{\downarrow}$ unique up to $\approx_P$, and $s \approx_E t$ exactly when
$s{\downarrow} \approx_P t{\downarrow}$. The conditions are a finite test, and a failure is refused
with the law and the reason.

*Derivations.* Give each leaf occurrence of an item a distinct label, so that a labelled member
of a class fixes which occurrence went where. A *match* of a premise $p$ against the class of an
item $c$ assigns a labelled class to each variable of $p$ such that $p$ under the assignment is
$\approx_E$-equal to the labelled $c$. A derivation is a finite tree of input nodes (an
occurrence of a fact or a lexical entry) and rule nodes, a rule node carrying its rule, one match
per premise against the class its child concludes, and its children; the occurrences of a
variable must agree up to $\approx_E$. Two derivations are equal when their roots have the same
rule or input occurrence, the same matches, and equal children. The weight of a class is the
semiring sum of the weights of its derivations, each the product of its rule and input weights.

Three consequences follow from the definition. First, structural steps are not nodes: a law
applied and then undone yields the same labelled term, the same match, and so the same
derivation, adding no derivation and no weight. Second, two occurrences with equal labels in
`fork(plain, np, np)` give the two matches $\{X \mapsto 1, Y \mapsto 2\}$ and
$\{X \mapsto 2, Y \mapsto 1\}$ under exchange, so both derivations count. Third, a rule node
keeps its rule, so two rules of weights 2 and 3 with one premise and one conclusion give two
derivations of total weight 5, as does an input fact of weight 2 beside one of weight 3 whose item
is $\approx_E$-equal to it.

*Chart.* The chart keeps one entry per class under a canonical member, the canonical member modulo
$P$ of its reduced form. When the laws that
mention a binary operation, other than its unit laws, are exactly its associativity, its commutativity, or both, and mention
no other operation, the canonical member is the standard normal form modulo those laws
([Baader and Nipkow 1998](https://doi.org/10.1017/CBO9781139172752)): the nested
applications of the operation are flattened, their arguments sorted under the order comparing the
head, then the arguments from left to right (with commutativity), and nested to the right (with
associativity). This takes $O(n \log n)$ comparisons for $n$ arguments. Commutativity alone sorts
the two arguments. Terms with bound variables are compared by their de Bruijn spelling, so the
order respects $\alpha$-equivalence. For any other permutative laws the canonical member is the
least member of the class in that order, found by enumerating the class's top decompositions:
the ways of writing a member as a template applied to argument classes, closed under every law
applied at the root in both directions. A premise is matched at each template node against the
top decompositions it admits. For a recognized operation these are generated directly as the
splits of the flattened arguments into two parts, and a pattern argument that cannot be an image
of the operation admits only a single argument, so picking one hypothesis out of a context of $n$
takes $n$ splits rather than $2^n - 2$. Under unit laws a premise is matched once per *unit
instance*: at each place where a unit law applies to $p$ under some assignment of units to its
variables, either those variables take the units and $p$ is reduced, or the assignment is excluded.
The instances partition the assignments of reduced terms to the variables of $p$, and the reduced
form of $p$ under an assignment is the reduced instance under it. A premise with $k$ variables that
may take a unit thus has at most $2^k$ instances for each unit, each matched modulo $P$ alone, and
the infinite class is never enumerated. Matches are compared as labelled classes, so equal results
are counted once. The number of decompositions enumerated per class is bounded by a fixed limit,
and reaching it stops the run with the class and the limit. Every class member reached, law step
tried and match attempted spends the fuel of the run that asks for it.

*Cycles.* The laws add no derivation step, so a cycle runs through rules only, but a rule may
close one by deriving an item $\approx_E$-equal to its premise: `s(fork(plain, a, b)) |-
s(fork(plain, b, a))` is a cycle under exchange and none without it. The check that refuses a
cyclic deduction in a semiring without a guaranteed fixed point thus compares a conclusion with a
premise up to the laws, reading each subterm headed by an operation the laws relate as a fresh
variable. This is sound, since a law rewrites only inside such subterms, and it keeps the size
measure that rules out shrinking cycles, since a permutative law preserves every operation and
variable occurrence that the measure counts. Under unit laws the size of a class is that of its
reduced form, and each rule is replaced by its unit instances before the comparison:
`s(fork(plain, X, Y)) |- s(X)` shrinks unless $Y$ is the unit, where it derives its own premise. In an idempotent semiring, or one declared closed
or $\omega$-continuous, the cycle runs to its fixed point as in any chart.

*Certificates.* A finite witness records, for each premise of a rule node, the conversion from
the child's conclusion to the premise instance the rule matched: a list of steps, each a law by
name, a direction, a substitution of the law's variables, and a position as a path of argument
indices. Replay applies each step to the term it is given, refuses a step whose law the deduction
does not select or whose side does not occur at the position under the substitution, and then
checks the rule as in a deduction without laws.

*Obligations.* The quotient establishes the equations of the view that states the laws. It does
not establish those of an interpretation $h$ of the deduction's proofs, which must satisfy
$h(d) = h(d')$ whenever $d$ and $d'$ differ only in which member of a class a term stands for.
The checker establishes this by a sufficient condition: no operation binds a term of a sort a law
rewrites and no result type depends on one, so $h$ reads each premise only through its value. An
index map $m$ must satisfy $m(\tau(l)) = m(\tau(r))$ for each law. A rule guard may read only
natural-number coordinates. Each condition is sound and incomplete, and a failure reports the law
and its theory.

## 9. Schematic rules

A variable of a rule that occurs in its conclusion and in no premise is *schematic*. Write
$\mathrm{gr}(t)$ for the set of ground instances of a term $t$ with variables, each variable
replaced by a ground term of its sort. A rule $r$ with schematic variables stands for all its
instances, so the ground meaning of a deduction is unchanged: the derivable ground items are the
least set closed under every ground instance of every rule. A *schematic item* is an item with
metavariables, and stands for $\mathrm{gr}$ of itself.

*Search.* Certificate search computes the closure by hyperresolution
[@robinson1965machine; @robinson1965hyper]: a rule fires on admitted items, renamed apart, by the
most general unifier $\sigma$ of its premises with them, and admits $\sigma$ applied to its
conclusion unless an admitted item is a variant of it. A ground goal $g$ is proved when
$g \in \mathrm{gr}(c)$ for an admitted $c$.

1. *Soundness.* An instance of a rule under a substitution is an instance of the rule, so every
   member of $\mathrm{gr}(c)$ of an admitted $c$ is derivable. A guard is a computation on ground
   values, so the checker refuses a guard, or arithmetic, on a variable that a premise may bind to
   an open term; which variables may is a groundness analysis over the slots of the judgments, an
   over-approximation that keeps the refusal sound.
2. *Completeness.* By the lifting lemma, every derivable ground item is in $\mathrm{gr}(c)$ for
   some admitted $c$ of the closure under most general unifiers. A closure that finishes without
   such a $c$ for $g$ shows $g$ is not derivable, which makes the refutation sound.
3. *Certificates.* A certificate is the derivation of $c$ instantiated by the matcher of $c$ to
   $g$, each metavariable the goal leaves open set to the least ground term of its sort. Every
   instance of a derivation is a derivation, so the certificate is ground and replays as any
   other; it needs the sort to be inhabited, which the checker requires.
4. *Termination.* The closure up to variants may be infinite. The item and work limits bound it,
   and a cut-off closure gives an incomplete result.

Only the Boolean semiring is admitted. A schematic item stands for infinitely many ground
derivations whose weights, in another semiring, depend on the instance; the Boolean sum over
them is the existence of one.

*Structural laws.* Under laws $E$ the closure needs unification modulo $\approx_E$, which is
finitary for associativity and commutativity [@plotkin1972building; @stickel1981unification;
@baader2001unification] but which the checker does not decide in general. It admits a schematic
variable only at a sort $s$ the laws are *stratified* against: no law rewrites $s$ and no term of
sort $s$ contains one a law rewrites. Then for a pattern $p$ and an item $t$ the class of
$\gamma(t)$ is $\gamma$ applied to the class of $t$ for every substitution $\gamma$ of
metavariables, since a law step never moves or inspects a subterm of sort $s$. Cutting every
subterm of $p$ at a stratified sort out into a hole gives a skeleton whose matches against the
class of $t$ are finite (section 8); unifying each hole with the subterm the match puts there,
syntactically, gives a complete set of unifiers modulo $\approx_E$.

## 10. Abstraction in a premise

A slot whose sort has binders holds terms with de Bruijn indices, so items equal up to the names
of bound variables are one item. Write $t[u_1, \dots, u_n]$ for the instantiation of a body $t$
with $n$ parameters: each parameter replaced by its value, without capture. A premise
instantiation $M[v_{i_1}, \dots, v_{i_n}]$ of a rule variable $M$ at variable terms $v_i$ with
distinct indices, each index fixed by the earlier premises or positions, is an *abstraction*. It
matches a term $s$ under a binding $\beta$ exactly when

$$
\beta(M)[v_{i_1}, \dots, v_{i_n}] = s
\quad\text{and}\quad
v_{i_1}, \dots, v_{i_n} \notin \mathrm{fv}(\beta(M)),
$$

and the body is then $\mathrm{abs}(s)$, the term $s$ with every free occurrence of each
$v_{i_k}$ replaced by the $k$-th parameter. The second conjunct is the eigenvariable condition of
the generalization rule [@gentzen1935untersuchungen]: in
$\mathrm{has}(N + 1, P, M[v_N]) \vdash \mathrm{has}(N, \mathrm{Gen}(P), \forall x.\,M[x])$ the
conclusion generalizes $v_N$ at every occurrence, and a body that mentions $v_N$ outside the
abstraction does not match, though substitution alone would admit it. The solution is unique
when it exists, since $\mathrm{abs}$ is a function, and it exists unless $s$ mentions a variable
bound around the occurrence that is not named. At variables the scopes around it bind, an
abstraction is a higher-order pattern [@miller1991logic], and the condition holds of every
solution, so there it is the inverse of substitution. Any other premise instantiation is
computed from variables bound before it and compared, and a conclusion's instantiations are
built by substitution.

The engines agree on this meaning. The elaborated closure and the checker abstract at the first
occurrence and compare bodies at a later one. The agenda engine matches each premise alone and
joins the matches, so an abstraction whose indices another premise binds is solved once the join
is complete. Certificate search over schematic items abstracts a term only when the abstraction
is exact for every instance: each metavariable in it has a scope at or below the least named
variable, so no instance puts a named variable where the metavariable stands. Otherwise it lowers
those scopes, which keeps a subset of the instances and so stays sound, and it reports a closure
that finishes without the goal as incomplete, never refuted.

## 11. Views in patterns

Let $\tau$ be a type that the signature of a module parameter leaves abstract, and
$v : \tau \to T$ a total pure operation the signature states, with $T$ an application of a
declared family. A pattern $p$ of $T$ written in a rule where a value of $\tau$ is expected is an
abbreviation: the rule holds a fresh variable $x : \tau$ in its place, one for each distinct $p$,
and the equation $v(x) = p$ among its premises. A rule with premises $P_1, \dots, P_n$, equations
$v_1(x_1) = p_1, \dots, v_m(x_m) = p_m$ and conclusion $C$ thus derives $\beta(C)$ exactly for the
ground substitutions $\beta$ of all its variables under which every $\beta(P_i)$ is derived and
$v_j(\beta(x_j)) = \beta(p_j)$ for each $j$.

The elaborator orders the equations so that $x_j$ occurs in a premise or in some $p_i$ with
$i < j$, and refuses a rule for which no such order exists. Given the premises' matches, each
$\beta(x_j)$ is then ground when $v_j$ is applied to it, and matching the ground value
$v_j(\beta(x_j))$ against $p_j$ has at most one solution, which extends $\beta$ or contradicts
it. It follows that

1. the equations leave a rule at most one instance per match of its premises, so a weight counts
   each derivation as the rule over the concrete constructors would;
2. the immediate consequence operator of the rules is monotone and the least fixed point is the
   meaning of the deduction, as with rule guards, since $v_j$ is a function of matched values
   alone; and
3. a certificate records $\beta$ on every variable, the $x_j$ included, and its replay evaluates
   each $v_j$ again, so that a certificate whose values contradict an equation is refused.

Let $h$ be an instance of the functor at a type with constructors, whose view sends each
constructor application $c(\vec{y})$ to a constructor application of $T$ over the same variables,
with distinct constructors sent to patterns that do not unify. The rule at $h$ derives what the
rules obtained by replacing each $p$ by every $c(\vec{y})$ whose image it matches derive, in every
semiring. For a view that is not injective a pattern has several such preimages, and the
equations read it as their disjunction; this is why no pattern stands in a conclusion alone.

In a schematic search (section 9) a view's argument must be ground, so the groundness analysis
refuses a rule whose view may read an open term. No premise relation contains the variables an
equation binds, so a rule with one is matched premise by premise, and a planner refuses it a
multiway join.

## 12. Computed conclusions

An expression $e$ written in a conclusion, at a slot of type $T$, is likewise an abbreviation.
Its variables $\vec{x}$ are matched by the premises, and it denotes a pure total computation
$f_e : \tau_1 \times \dots \times \tau_k \to T$ of their values. The rule holds a fresh variable
$z : T$ in its place, one for each distinct $e$ and $T$, with the equation $f_e(\vec{x}) = z$. This
is an equation of section 11 whose pattern is a variable no premise contains, so it always has
the one solution $\beta(z) = f_e(\beta(\vec{x}))$. The three consequences above hold with it: a rule
has one instance per match of its premises, the consequence operator is monotone, and a
certificate records $\beta(z)$ and its replay computes it again.

Two instances that differ on the premises may agree on the conclusion, since $f_e$ need not be
injective. They are two derivations of one item, and its weight is their sum in the semiring.

At a slot of positions, $T$ is the natural numbers and $f_e$ takes values in the integers. The
equation has no solution when the value is negative, so the instance is absent from the
deduction, in the chart and in certificate checking alike.

Under structural laws (section 8) the items of a deduction are classes of $\equiv_E$. A rule's
instances are closed under the laws only if $f_e$ gives equal values at equivalent arguments.
Numbers, strings and data values are equivalent only to themselves, so an expression of them
satisfies this. An item variable need not, and an expression that reads one is refused. The
matched items are ground at each evaluation in a schematic search too: the groundness analysis
refuses a rule whose expression may read an open term.
