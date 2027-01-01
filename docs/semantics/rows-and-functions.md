# Rows and functions

The Quivers Indexed Effect Core (QIEC) checks and evaluates records, variants,
row predicates, and function values. The translation lower in this chapter
eliminates these forms before compilation or transpilation. The
[language reference](../reference/qvr/records-variants-and-functions.qvr.md)
gives their surface forms.

The type system follows the qualified row types of Rose [@morris2019abstracting]
and requires every row at export to be closed. Row inference uses unification
with absence information, following Rémy [@remy1989type].

## 1. Rows {#1-rows}

Fix a countable set $\mathcal L$ of labels and the QIEC value types $\tau$ of
[Typing and checking](typing.md). A *row* is

$$
\rho \;::=\; \ell_1 : \tau_1, \dots, \ell_n : \tau_n \;\mid\; \ell_1 : \tau_1, \dots, \ell_n : \tau_n \mid r
$$

with pairwise distinct labels $\ell_i$, read up to permutation, and an optional tail $r$, a static
variable of kind $\mathsf{Row}$. Write $\mathrm{lab}(\rho)$ for the explicit labels of $\rho$ and call
$\rho$ *closed* when it has no tail. Every row is stored with its labels sorted, so a closed row has a
canonical position $\mathrm{pos}_\rho(\ell) \in \{0, \dots, n-1\}$ for each of its labels, and two closed
rows are equal exactly when they have the same entries.

A record type $\{\rho\}$ and a variant type $\langle \rho \rangle$ are formed from any row. A
well-formed type proves absences: in $\{\ell : \tau \mid r\}$ the tail $r$ cannot hold $\ell$, since the
labels of a row are distinct. The checker collects these absences, for each declaration, into a
*lacks set* $\mathrm{lacks}(r) \subseteq \mathcal L$ for every row variable.

## 2. Predicates and entailment {#2-predicates}

A declaration's telescope may state predicates over its rows:

- *containment* $\rho_1 \lesssim \rho_2$ (surface `{...} <= r`): every entry of $\rho_1$ is an entry
  of $\rho_2$;
- *combination* $\rho_1 \odot \rho_2 \sim \rho_3$ (surface `r ++ s ~ t`): $\rho_1$ and $\rho_2$ have
  disjoint labels and their union is $\rho_3$;
- *optional containment* $\rho_1 \mathrel{\lesssim^?} \rho_2$, with $\rho_1$ closed: every label of
  $\rho_1$ that $\rho_2$ has, it has at the same type. No surface form states it; generated
  computations state it of the records they complete (§3).

For closed rows, each predicate has its set-theoretic meaning. For open rows, a predicate holds
when it holds at every closed instantiation of its row variables that respects the lacks sets. Let
$\Theta$ be the predicates and lacks sets in scope in a body. The checker decides
$\Theta \vdash \pi$ syntactically:

- $\Theta \vdash \rho_1 \lesssim \rho_2$ when $\rho_1 \lesssim \rho_2 \in \Theta$, or when every explicit
  entry of $\rho_1$ is an explicit entry of $\rho_2$ (or lies in the tail of $\rho_2$ by a stated
  containment) and the tail of $\rho_1$ is absent, equal to the tail of $\rho_2$, or contained in it
  by a stated containment;
- $\Theta \vdash \rho_1 \odot \rho_2 \sim \rho_3$ when the predicate is in $\Theta$, or when each explicit
  entry of either part is an explicit entry of $\rho_3$ and provably absent from the other part, and
  the two tails combine into the rest of $\rho_3$: both absent with nothing left; one absent and the
  other equal to the rest; or both present and related by a stated combination;
- $\Theta \vdash \rho_1 \mathrel{\lesssim^?} \rho_2$ when, for each entry $\ell : \tau$ of $\rho_1$,
  either $\rho_2$ has $\ell : \tau$ explicitly (or in its tail by a stated containment), or $\ell$ is
  not explicit in $\rho_2$ and its tail is absent, lacks $\ell$, or is the larger row of a stated
  optional containment whose smaller row has $\ell : \tau$.

**Proposition 1 (soundness and completeness).** If $\Theta \vdash \pi$ then $\pi$ holds at every
instantiation satisfying $\Theta$. If every row of $\pi$ is closed, then $\Theta \vdash \pi$ exactly
when $\pi$ holds.

*Proof sketch.* Each clause either reads a hypothesis or compares explicit entries, which an
instantiation leaves in place; a tail is equal to itself under every instantiation, and an absence
in the lacks set holds under every instantiation by the well-formedness argument of §1. For closed
rows, every clause reduces to a comparison of finite label sets with their types, which is the
definition of the predicate. $\square$

Completeness for open rows is not claimed: a predicate implied by two stated predicates together,
such as transitivity of containment through an intermediate variable, may need to be stated
itself. The checker reports the predicate it could not derive, so the author can add it.

## 3. Typing {#3-typing}

The rules extend the judgment $\Gamma; \Theta \vdash v : \tau$ of [Typing and checking](typing.md)
for values and $\Gamma; \Theta \vdash c : \tau \mathbin{!} \varepsilon$ for computations, where
$\varepsilon$ is an effect row. Records:

$$
\frac{\Gamma;\Theta \vdash v_i : \tau_i \quad \text{labels distinct}}
     {\Gamma;\Theta \vdash \{\ell_1 = v_1, \dots, \ell_n = v_n\} : \{\ell_1 : \tau_1, \dots, \ell_n : \tau_n\}}
\qquad
\frac{\Gamma;\Theta \vdash v : \{\rho\} \quad \Theta \vdash (\ell : \tau) \lesssim \rho}
     {\Gamma;\Theta \vdash v.\ell : \tau}
$$

$$
\frac{\Gamma;\Theta \vdash v : \{\rho_1\} \quad \Gamma;\Theta \vdash w : \{\rho_2\} \quad \Theta \vdash \rho_1 \odot \rho_2 \sim \rho_3}
     {\Gamma;\Theta \vdash v \mathbin{+\!\!+} w : \{\rho_3\}}
\qquad
\frac{\Gamma;\Theta \vdash v : \{\rho\} \quad \Theta \vdash (\ell : \tau) \odot \rho' \sim \rho}
     {\Gamma;\Theta \vdash v \setminus \ell : \{\rho'\}}
$$

Completion fills the fields a record omits from a record of defaults. For a closed result row
$\rho$ and closed defaults row $\delta \lesssim \rho$, write $\rho \setminus \delta$ for the entries
of $\rho$ whose labels $\delta$ lacks:

$$
\frac{\Gamma;\Theta \vdash v : \{\rho_v\} \quad \Gamma;\Theta \vdash d : \{\delta\} \quad
       \Theta \vdash \rho \setminus \delta \lesssim \rho_v \quad \Theta \vdash \delta \mathrel{\lesssim^?} \rho_v}
     {\Gamma;\Theta \vdash \mathrm{complete}(v, d) : \{\rho\}}
$$

Its value has, for each label of $\rho$, the field of $v$ when $v$ has the label and the field of
$d$ otherwise. The rule needs $\rho_v$ only up to its tail: a computation over a record
$\{\mid r\}$ that states both predicates completes whatever record a call passes, and the copy at
the call's closed row (§6) reads each label from one side.

Extension $\{v \;\mathtt{with}\; \ell = w\}$ is $\{\ell = w\} \mathbin{+\!\!+} v$. Variants are dual:
an injection $\langle \ell = v \rangle$ has type $\langle \rho \rangle$ whenever
$\Theta \vdash (\ell : \tau) \lesssim \rho$; a case function over the closed row $\rho$ has type
$\langle \rho \rangle \to \sigma$ when it has one branch of result $\sigma$ per label; and the join
$f \mathbin{+\!\!+} g$ of $f : \langle \rho_1 \rangle \to \sigma$ and $g : \langle \rho_2 \rangle \to \sigma$ has type
$\langle \rho_3 \rangle \to \sigma$ when $\Theta \vdash \rho_1 \odot \rho_2 \sim \rho_3$.

A *function type* $\tau_1 \to \tau_2 \mathbin{!} \varepsilon$ carries the effect row of its body. A
lambda checks its body as a computation with the captured context and no resumption in scope, and
an application performs the function's row:

$$
\frac{\Gamma, x : \tau_1; \Theta \vdash c : \tau_2 \mathbin{!} \varepsilon}
     {\Gamma;\Theta \vdash (x \mapsto c) : \tau_1 \to \tau_2 \mathbin{!} \varepsilon}
\qquad
\frac{\Gamma;\Theta \vdash f : \tau_1 \to \tau_2 \mathbin{!} \varepsilon \quad \Gamma;\Theta \vdash v : \tau_1}
     {\Gamma;\Theta \vdash f(v) : \tau_2 \mathbin{!} \varepsilon}
$$

Excluding the resumption from a lambda's context keeps a captured continuation from escaping the
handler clause that owns it, so the one-shot and multi-shot discipline of
[Effects](effects.md) is unaffected by closures. A call of a computation whose telescope binds rows
or open effect rows instantiates them, checks every instantiated predicate by entailment in the
caller's $\Theta$, and, when an argument is a function, unifies the open effect row of the parameter's
arrow with the argument's row, respecting its lacks constraints.

Unannotated lambdas and case functions bound with `let` are typed by [Hindley-Milner](https://en.wikipedia.org/wiki/Hindley%E2%80%93Milner_type_system) inference over
rows: each field access, extension, restriction, and injection introduces a fresh tail; tails unify
with Rémy's rule, which refuses to bind a tail to a row holding a label in its lacks set; and each
concatenation adds its combination predicate to the scheme. The scheme is principal: every type
the expression has is an instance of it. It is instantiated at each use.

### Field defaults {#field-defaults}

A field of a `record` declaration may give a default, `record Opts {a : Int, b : Real = 0.5}`.
The default is a closed value of the field's type, written as any pure expression, and may
mention the declaration's static binders. Wherever a closed record type is expected, at a
return, an annotated binding, or a call argument, a record value whose fields are some of that
type's at their types, and which omits only defaulted fields, is completed with the defaults of
the declaration that names the type, instantiated at the expected type. A declaration names a
type rather than introducing one, so the defaults apply to every value expected at the type,
whether it is written `Opts` or spelled out. Two declarations that name one type with different
defaults leave the completion ambiguous, and a value relying on it is refused, and the refusal lists both. A
default anywhere other than a field of a `record` declaration is refused.

## 4. Evidence {#4-evidence}

At a closed row, a predicate has evidence:

- the evidence of $\rho_1 \lesssim \rho_2$ is the tuple $(\mathrm{pos}_{\rho_2}(\ell))_{\ell \in \mathrm{lab}(\rho_1)}$;
- the evidence of $\rho_1 \odot \rho_2 \sim \rho_3$ is the pair of tuples
  $(\mathrm{pos}_{\rho_3}(\ell))_{\ell \in \mathrm{lab}(\rho_1)}$ and
  $(\mathrm{pos}_{\rho_3}(\ell))_{\ell \in \mathrm{lab}(\rho_2)}$;
- the evidence of $\rho_1 \mathrel{\lesssim^?} \rho_2$ is, for each label of $\rho_1$, its position
  in $\rho_2$ when $\rho_2$ has it and nothing otherwise, so a completion reads each label of its
  result from the record or from the defaults.

Projection, restriction, and concatenation of records become tuple projections and tuple
constructions at these offsets; an injection becomes the constructor at its label's position; and a
join of case functions becomes a case whose branches are routed to the side whose evidence holds
the alternative. This is the evidence translation of Rose, specialized: rather than passing
evidence at run time, every computation with row binders is copied at the closed rows of its calls,
so each offset is a constant and no evidence value exists in the translated program.

**Proposition 2 (coherence).** For closed rows, the evidence of a predicate is unique.

*Proof.* Labels within a row are distinct and rows are stored sorted, so
$\mathrm{pos}_\rho$ is a function of $\rho$ alone, and each evidence tuple is determined by the
predicate's rows. $\square$

Coherence makes the translation independent of how a predicate was derived: any two
derivations of $\Theta \vdash \pi$ at closed rows give the same offsets, so the translated program
does not depend on the choices of the checker. This would fail with scoped labels, where a row may
repeat a label; QVR rows do not admit them, and a repeated label is refused with
`qiec-row-overlap`.

## 5. Iteration over labels {#5-iteration}

Generic programming over rows, as in Rω [@hubers2023generic], needs operations that range over the
labels of a row: an *analysis* that eliminates a variant by one function of the label and payload,
and a *synthesis* or *fold* that builds or consumes a record field by field. Let
$\rho = \ell_1 : \tau_1, \dots, \ell_n : \tau_n$ be closed, with $\ell_1 < \dots < \ell_n$ in the
canonical order of §1, and write $e[\ell_k]$ for $e$ with its label parameter replaced by the
string literal $\ell_k$. The rules are

$$
\frac{\Gamma;\Theta \vdash x : \{\rho\} \quad \Gamma;\Theta \vdash i : \sigma \quad
      \Gamma, a : \sigma, v : \tau_k;\Theta \vdash e[\ell_k] : \sigma \;\; (1 \le k \le n)}
     {\Gamma;\Theta \vdash \mathtt{fold\_fields}(x, i, a \mapsto l \mapsto v \mapsto e) : \sigma}
$$

$$
\frac{\Gamma;\Theta \vdash x : \{\rho\} \quad
      \Gamma, v : \tau_k;\Theta \vdash e[\ell_k] : \sigma_k \;\; (1 \le k \le n)}
     {\Gamma;\Theta \vdash \mathtt{map\_fields}(x, l \mapsto v \mapsto e) : \{\ell_1 : \sigma_1, \dots, \ell_n : \sigma_n\}}
$$

$$
\frac{\Gamma;\Theta \vdash w : \langle \rho \rangle \quad
      \Gamma, p : \tau_k;\Theta \vdash e[\ell_k] : \sigma \;\; (1 \le k \le n)}
     {\Gamma;\Theta \vdash \mathtt{case\_alternatives}(w, l \mapsto p \mapsto e) : \sigma}
$$

together with $\mathtt{get\_field}(x, \ell_k) : \tau_k$ and
$\mathtt{if\_alternative}(w, \ell_k, q \mapsto e, o) : \sigma$ when
$\Gamma, q : \tau_k \vdash e : \sigma$ and $\Gamma \vdash o : \sigma$, for a label $\ell_k$ of
$\rho$ known statically. Each operation denotes a finite term: the fold denotes
$e[\ell_n](\cdots e[\ell_1](i, x.\ell_1) \cdots, x.\ell_n)$, the map the record of the
$e[\ell_k]$ at $v = x.\ell_k$, and the analysis the case over $w$ with one branch per label, which
is how the elaborator expands them.

The premises quantify over the labels of $\rho$, so they are decidable only when $\rho$ is closed. A
row that ends in a variable is refused (`qiec-row-open`), since the number of premises is not yet
known. A computation whose telescope binds rows and whose body iterates over them is therefore
typed by instance: each call fixes its static arguments, which must be closed, and the body is
checked once per distinct tuple of arguments, as an ordinary computation with no binders. This
departs from Rω, which types a generic body once, over an abstract label and payload type with a
containment predicate, and so needs a class constraint for every operation the body uses at the
payload type. Typing by instance lets the body use whatever its field types offer, such as `==` at
`Real` and at `Int`; the cost is that an error in a generic body appears at the first call whose
rows expose it, at that call's position.

**Proposition 4 (finite instantiation).** The instances of a module's generic computations are
finite.

*Proof.* Instances are keyed by their closed static arguments, so a repeated key reuses an
instance. A call that would begin an instance of $g$ while an instance of $g$ at arguments whose
spelling is no longer is in progress is refused. Along any chain of nested instances, the
instances of each one generic computation therefore have strictly decreasing argument lengths, so
the chain is finite; each body makes finitely many calls, so the tree of instances that the
module's calls begin is finite. $\square$

Because instances have no binders, §6 treats them like any other computation: their record and
variant operations are rewritten by evidence, and the case functions the analysis builds are applied
where they are built, so no closure family is generated for them.

## 6. Elimination {#6-elimination}

The reference machine evaluates records as label maps, variants as tagged values, and lambdas as
closures pairing a lifted body with its captured environment, sharing the call frame discipline of
named calls so that a closure's draws have stable addresses. Everything compiled or transpiled
reads the module $\mathcal E(M)$ produced from the checked module $M$ by five passes:

1. **Template specialization.** A static binder is *fixed* when it is a row binder, or occurs in a
   function type or a row predicate of its computation, or in an argument the computation passes
   at a fixed binder of a template it calls. A computation with a fixed binder, a predicate, or an
   open effect row on an arrow parameter is a template; each call is replaced by a call of its copy
   at the call's closed arguments for the fixed binders. The copy keeps the template's other
   binders, so a call may pass there the caller's own binders or the skolems a pattern on an
   existential constructor binds, and a computation that recurses over an indexed family at the
   indices of its subterms needs no copy per index. Specialization terminates because a template's
   copies are keyed by their closed fixed arguments; a template that calls itself at a larger row
   (polymorphic recursion) has no finite set of copies, and the translation refuses it.
2. **Row desugaring.** Every record and variant operation is rewritten by its evidence (§4).
3. **Closure conversion.** Each lambda becomes a lifted computation taking its captured values and
   its argument. For each function type, a family `__Closure_n` has one constructor per lambda of
   that type, whose fields are the lambda's captured values, and an application becomes a `case`
   on the constructor followed by a call of the lifted computation [@reynolds1972definitional].
   A captured value's type may mention a binder of the enclosing computation or a skolem of an
   enclosing case branch. Each such static variable becomes a binder of the lifted computation and
   an existential binder of the constructor, whose static argument at the closure is the variable
   itself, so the closure family stays indexed by nothing
   [@minamide1996typed]. The lambda is first read under the most general unifier of its branches'
   givens, under which it was checked, so the lifted computation checks with no givens.
4. **Erasure.** Records become tuples (a single field becomes the field itself), each variant type
   becomes a generated family with one constructor per label, and each function type becomes its
   closure family, including when it instantiates a parameter of a family or computation.
5. **Function specialization.** A call whose function argument is a known constructor is replaced by
   a call of a copy of the callee with that constructor fixed when the parameter's declared erased
   type is the closure family. Generic computations retain their abstract type parameters and pass
   the corresponding closure family as a static argument. Copies are keyed by the constructor,
   and the keys of one module are finite.

These passes act on the bodies of named computations and on each handler's
return and operation clauses. A clause binds the handler parameters followed
by its own parameters. Thus a lambda in the clause may close over arguments
of the handler and of the operation. It cannot capture the resumption, since
the checker clears the resumption under a lambda. A handler with a fixed
binder has one copy per instantiation of its fixed arguments. The tests in
`tests/qiec/test_clause_elimination.py` compare the values of these programs
before translation, after each strategy and after handler discharge.

The result is validated by the same checker as any module, and contains no record, variant, row,
predicate, lambda, or application; `quivers.qiec.elimination.is_first_order` decides this.

**Proposition 3 (adequacy of elimination).** For every closed computation $c$ of $M$, the reference
machine gives $c$ in $M$ and its image in $\mathcal E(M)$ the same result, the same sequence of
requests, and the same addresses of sites, up to the renaming of generated computations.

*Proof sketch.* Specialization substitutes closed static arguments, which commutes with evaluation.
Row desugaring replaces a label lookup in a canonically ordered map by a positional lookup at the
label's canonical position (Proposition 2). Closure conversion is Reynolds' defunctionalization:
the `case` on a closure constructor selects exactly the lambda that built it, and the lifted body
receives exactly the captured values and the static arguments they are typed at; the application
allocates one call frame in both modules, so addresses agree. Erasure is a bijection on values of
each type. Function specialization unfolds one `case` whose scrutinee is a known constructor.
$\square$

The tests in `tests/qiec/test_elimination.py` check the proposition on programs covering each
construct: each is run on the reference machine as written and after translation with both
strategies, specialization and pure defunctionalization, and the values must agree exactly; a
program with draws is compiled, and its log joint is compared with the reference machine's and with
an independent closed form.

## 7. Limits {#7-limits}

Four restrictions follow from requiring every exported program to be first order and finite.
First, a template, and every iteration over labels, must reach closed rows; a row variable that
reaches export or an iteration open is refused. Second, polymorphic recursion over rows is refused,
since it has no finite set of copies. Third, a function type must be closed once templates are
specialized: a template called where a fixed binder's argument is a skolem a pattern binds, or a
lambda whose own type mentions such a skolem, has no closure family, and the translation refuses
it and reports the computation and the call or the function. This restriction
also applies to a function type in an operation signature. If the type mentions
a binder of the operation or its effect, the translation refuses the request
with `qiec-open-operation`. Such a program still runs on the
reference machine, and the compiler records the refusal against each program of the module, at the
first step of its body, for the uses that need the compiled runtime. Fourth, a target without a
`case` on families accepts a function value only when the function is known at its call.
