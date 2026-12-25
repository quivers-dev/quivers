# The meta phase and deriving

The [meta phase](../reference/qvr/meta-and-deriving.md) maps a parsed module to
a run-time module. Its checks constrain what the phase can compute and which
generated declarations can appear in the result.

## Two phases

Write $M$ for a parsed module and split its statements into the meta part $M_1$ (meta
declarations, static assertions, splices, deriving requests, meta imports) and the run-time part
$M_0$. Let $D(M_0)$ be the index sorts and families of $M_0$ that mention only builtin types and
such data, closed under that condition. The meta module is

$$
\mathcal{M}(M) = L \cup D(M_0) \cup M_1^{\mathrm{decl}} \cup W(M_1),
$$

where $L$ is the meta-phase library (its prelude and built-in handlers), $M_1^{\mathrm{decl}}$ the
meta declarations and meta-imported declarations, and $W(M_1)$ one computation per assertion,
splice, and deriving request. $\mathcal{M}(M)$ is checked by the ordinary checker, and its
computations run on the reference machine. Meta code may read the data $D(M_0)$.
The checker reports `qiec-phase` if $M_0$ refers to a declaration of
$M_1^{\mathrm{decl}}$. Computations remain local to their phase, following the
staging discipline of multi-stage programming without cross-stage persistence
of computations [@taha2000metaml].

## Assertions and splices

A static assertion $a$ denotes the value $\llbracket a \rrbracket \in \{\mathsf{true},
\mathsf{false}\}$ of its condition on the reference machine; the module checks only if every
assertion denotes $\mathsf{true}$. A splice of generator $g$ at arguments $\vec{v}$ denotes the
declarations read back from $\llbracket g(\vec{v}) \rrbracket$, a value of the closed syntax
families. The run-time module is

$$
\mathcal{E}(M) = M_0 \cup \bigcup_{s} \mathrm{read}(\llbracket s \rrbracket),
$$

with each generated declaration placed at its splice site. Quoted syntax is typed by its syntactic
category, which the closed families enforce, and a generated declaration is typed by checking
$\mathcal{E}(M)$, so it is held to the same standard as hand-written code [@xie2022staging]. A
generated declaration that is identical to one generated before it is one declaration; two
generated declarations of one name that differ are refused.

A static assertion in the body of a deduction signature $S$ is a function $p$ from rule sets to
$\{\mathsf{hold}\} \cup (\mathit{Name} \times \mathit{Reason})$. For a deduction $D$ let $R(D)$ be the
rule set of its composition: its rules, the laws its views take, and the images of the operations
they relate, as values of the closed families that quote them. The module checks only if
$\llbracket p \rrbracket(R(D)) = \mathsf{hold}$ for every $D$ that extends $S$. The property need not be
preserved when rules are added or removed, so it is evaluated at each $R(D)$ and never at $S$ alone.
The function is required to be total, by the size-change check that rule guards pass.

Every meta computation is pure at its evaluation boundary, except that it may refuse through the
prelude's `refusal` instance, which the evaluation handles into an outcome; a refusal fails the
check at the request. Evaluation is bounded by a step budget, so the meta phase always terminates,
possibly by failing the check.

## Provenance

A generated declaration $d$ produced by generator $g$ has the provenance digest

$$
h(d) = H\big(L,\ \mathrm{src}(\mathrm{reach}(g)),\ \mathrm{inputs},\ \mathrm{src}(d)\big),
$$

where $\mathrm{reach}(g)$ is the set of module meta declarations $g$ reaches through calls,
$\mathrm{src}$ renders syntax without positions or comments, and the inputs are the generator's
arguments or the family description and the class's arguments. $h(d)$ changes exactly when a meta
input or $d$ changes, up to the collisions of the hash $H$, which is the content-hash domain's
`tagged_digest` of kind `meta-provenance`: BLAKE3 over the canonical JSON of the four parts. The provenance stands beside a
declaration's [content hash](content-identity.md), which identifies its meaning only, so a derived
declaration and an identical hand-written one hash alike.

## Descriptions and derived operations

A family $F$ with parameters $\Delta$ and indices $\Theta$ is a sum, over its constructors $c$,
of products of field types over $c$'s own telescope:

$$
F\,\Delta\,\Theta \;\cong\; \sum_{c} \Sigma_{\Gamma_c}\ \prod_{i} A_{c,i},
\qquad \Theta = \theta_c(\Gamma_c),
$$

a [polynomial functor](https://ncatlab.org/nlab/show/polynomial+functor) whose [initial algebra](https://ncatlab.org/nlab/show/initial+algebra+of+an+endofunctor) is $F$. Its *description* is the code of that functor as
meta-phase data [@chapman2010levitation; @devries2014true]. A deriving handler is a meta computation
from descriptions to declarations, and each built-in class is a generic interpreter of the code
[@magalhaes2010generic]:

* `Eq` is the least relation that relates two values built by the same constructor from related
  fields, with the field types' own equalities at the leaves;
* `Ord` is the lexicographic order on (constructor position, fields), with the field types' orders;
* `Hash` is a fold with the algebra $h \mapsto 31h + h_i \bmod (2^{31} - 1)$ seeded by the
  constructor's position, so $x = y$ implies equal hashes;
* `Fold` is the [catamorphism](https://en.wikipedia.org/wiki/Catamorphism) of the family's recursive group. The families $F_1, \dots, F_k$ whose
  fields mention one another are the initial algebra of one functor on $k$-tuples of types, and for
  an algebra $\alpha = [\alpha_c]_c$ on carriers $R_1, \dots, R_k$ the maps
  $(\!|\alpha|\!)_j : F_j \to R_j$ are the unique ones with
  $(\!|\alpha|\!)_j(c(\vec{x})) = \alpha_c(\vec{x}')$, where $x'_i = A_{c,i}[(\!|\alpha|\!)](x_i)$ is
  the action of the field's type on them [@meijer1991functional]. The action is $(\!|\alpha|\!)_j$ at $F_j$, the
  identity at a type without a member, componentwise at products, sums, records, variants and the
  entries of a tensor, composition at the result of a function type, and, at another family applied
  to types that hold a member, the map that rebuilds each of its constructors from its fields acted
  on. It exists exactly at the types where every member occurs strictly positively;
* `Map` and `Traverse` are the functorial and traversable actions on the last type parameter,
  `Traverse` sequencing the effects of its function in field order;
* `Quote[T via q]` is the catamorphism whose algebra is the interpretation of a [signature morphism](../reference/qvr/meta-and-deriving.md#quote)
  $q$ in $T$: each clause $q(c) = t_c$ is a term of $T$ over $c$'s field names, and
  $\mathrm{quote}(c(\vec{x})) = t_c[\vec{x}'/\vec{\mathrm{fields}}]$. Being a catamorphism, it is the
  unique such map.

Indices enter derived operations heterogeneously: a binary method takes its operands at separate
copies of the family's indices, so its definition needs no reasoning about index equality and
agrees with the homogeneous one where the indices coincide. A parametric family's instance takes
the method at each type parameter as a function argument, which the first-order boundary specializes
away before code generation.

Naturality along an inclusion follows from uniqueness: if $\iota : F \to F'$ includes a core
family's constructors into an extension's, and $q' \circ \iota = q$ clause by clause, then
$\mathrm{quote}_{F'} \circ \iota = \mathrm{quote}_F$, since both sides are catamorphisms out of $F$
with the same algebra. A deduction extension that preserves its core's clauses therefore preserves
its core's reification.

## What the checks refuse

| Check | Refuses |
| --- | --- |
| phase rule | a run-time reference to a meta declaration or meta-imported name |
| library names | a module declaration that reuses a meta-prelude name in a module with a meta phase |
| static assertion | a false or non-Boolean condition |
| static assertion about rules | a condition that is not total or not a verdict, or a deduction whose rule set fails it, at the rule |
| splice | a generator that is not a meta computation, returns something other than declarations, or refuses |
| deriving | a class that names no handler, a family that does not exist, a field whose type has no instance of the class (naming field and instance), a morphism missing a constructor or naming a foreign one, `Map` on a family without type parameters, `Arbitrary` on an indexed family or one with no non-recursive constructor |
| generated code | every check of the run-time module, reported at the splice with the generator named |
