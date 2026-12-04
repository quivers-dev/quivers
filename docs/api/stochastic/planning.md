# Plans

[`plan`][quivers.stochastic.planning.plan] receives a query, a
[`RulePresentation`][quivers.qiec.rules.RulePresentation], the weight algebra,
the recursion and accuracy contracts, and the retention. It returns a
[`Plan`][quivers.stochastic.planning.Plan] if an algorithm meets those
requirements. Otherwise [`PlanRefused`][quivers.stochastic.planning.PlanRefused]
gives the reason.

The [`PlanRecord`][quivers.stochastic.planning.PlanRecord] lets a caller check
why an algorithm qualified. It records the query's observable and differentiation
inputs, the numerical and derivative semantics of the accuracy contract, and
the failure policy. It also records the algebraic laws relied on, the presentation
analysis and any static acyclicity proof, the alternatives considered, and the
selected algorithm's assumptions and claim about the cost of its backward pass.

```python
from quivers.stochastic import plan

current = plan(query, presentation, LOG_PROB, Acyclic(), contract, NoRetention())
evaluation = current.run(occurrences, weights, like=torch.zeros((), dtype=torch.float64))
evaluation.value(goal)
current.gradient(occurrences, weights, goal, like=...)
```

## Two-pass evaluation

The executor is the two-pass evaluation of Eisner (2023, sections 5 and 6) on an
[`IndexedChart`][quivers.stochastic.indexed.IndexedChart]. Write $\mathcal I(x)$ for the
grounded rule instances concluding the item $x$, each a rule $r$ with weight $w_r$ and premise
items $p_1, \dots, p_n$ in premise order, and $a(x)$ for the sum of the input occurrences of $x$.
The value of $x$ is

$$
v(x) = a(x) \oplus \bigoplus_{e \in \mathcal I(x)} v(p_1) \otimes \cdots \otimes v(p_n) \otimes w_r.
$$

The first pass discovers every item and counts $|\mathcal I(x)|$ for each, storing no instance.
The second pass keeps, for every item, its count of instances that have not yet contributed; an
item whose count reaches zero is final, and its new instances are found and added to their
conclusions. A rule without premises is an instance with $n = 0$ whose conclusion validation makes
ground; it is counted and added before the first item is final.

**Lemma (each instance once).** Admit items one at a time, and let each admitted item $x$ trigger
every premise position whose form it has, enumerating at position $t$ the instances in which $x$
fills $t$, every premise is admitted, and no premise before $t$ is $x$. Then each instance is
enumerated exactly once.

*Proof.* Let an instance have premise items $p_1, \dots, p_n$ and let $x$ be the last of them to be
admitted. Before $x$ is admitted the instance has a premise that is not, so it is not enumerated.
When $x$ is admitted, let $t$ be the least position with $p_t = x$. At $t$ every premise is
admitted and none before $t$ is $x$, so the instance is enumerated there; at a later position $u$
with $p_u = x$ the premise $p_t$ before $u$ is $x$, so it is not. Items admitted after $x$ do not
fill this instance. The keyed lookups return each item of a form once, and matching a premise
pattern against an item is deterministic, so one choice of premise items gives one enumeration.
QED

How the other premises are found, by Generic Join from each trigger, and the bound that gives on
the lookups and candidates $J$ of each rule, are on [Indexed charts](indexed.md); the record
states both for every rule.

One item filling several premises, as in $c \leftarrow b, b, b$, thus contributes
$v(b) \otimes v(b) \otimes v(b) \otimes w$ once.

**Theorem.** If the derived hypergraph is acyclic, the second pass makes every discovered item
final, and $v(x)$ is the sum, over the derivations of $x$, of the product of their weights in
premise order. If it has a cycle, the items on or above it are never final, and the run is refused
with [`PlanRefusal.CYCLE`][quivers.stochastic.planning.PlanRefusal].

*Proof.* By the lemma, an item's count reaches zero exactly when every instance concluding it has
contributed, and an instance contributes once all its premises are final. If the hypergraph is
acyclic, induction on the longest path from the inputs shows that every item becomes final (this
is Kahn's (1962) argument for topological order). Conversely an item on a cycle waits on an
instance whose premise waits on it, so neither is ever final, and nor is any item above them. When
an item is final, each term of its sum is a product of final values, so by induction $v(x)$ is the
displayed sum with every $v(p_i)$ the sum over the derivations of $p_i$. Expanding the products of
sums by distributivity, which keeps the order of factors, gives one product per derivation in
premise order. Only associativity and commutativity of $\oplus$ and the two distributive laws are
used, so the product need not commute. QED

The products are taken in premise order with the rule weight last, as a derivation's factors are
read (children first, then the rule), so the algebra may be a
[`MatrixSemiring`][quivers.core.algebras.MatrixSemiring] whose product does not commute. Space is
the values, the counts and the chart's indexes, $O(V)$ for a fixed presentation; parent counts
are the only provenance kept, which is the [`ParentCounts`][quivers.qiec.contracts.ParentCounts]
retention.

## Requested evidence

With [`RequestedEvidence`][quivers.qiec.contracts.RequestedEvidence] as the retention, a run
keeps, for every derived item of a requested form, the edges that conclude it: its input
occurrences, each on its own, and its grounded rule instances with their premise items. They are
in [`Evaluation.evidence`][quivers.stochastic.planning.Evaluation], and nothing else of the
forest is kept.

**Theorem.** For every item $x$ of a requested form, the kept evidence of $x$ is the list of edges
of $x$ in the [packed forest](forest.md) of the same inputs, in the same order; no other item has
evidence.

*Proof.* The first pass and the forest's construction admit the inputs, then the rules without
premises, then items in the same queue order, and enumerate the same instances from each admitted
item. By the lemma above each instance is enumerated once, and the forest stores it as one edge
of its conclusion; the first pass keeps it exactly when its conclusion's form is requested. Inputs
are kept one edge per occurrence in both, and only items of requested forms are kept at all. So
the two lists of $x$ are equal, element by element. QED

The evidence of $x$ is one level of its derivations: each alternative's rule instance or input
occurrence, with the premise items it uses. A derivation of $x$ is recovered from it together with
the evidence of the premises, so requesting the forms of every item below $x$ recovers all of them,
and requesting fewer keeps less. The memory is $R$, the edges and premise references of the
requested items, beside the parent counts
([`with_requested_evidence`][quivers.stochastic.planning.with_requested_evidence]).

## Gradients

With autograd as the backward pass, the run is recorded on the autograd tape, which holds every
product and sum, using $P E$ elements beside the $V$ values. The indexed executor also accepts
`plan(..., backward="recompute")`. This pass keeps the values and the order in which they became
final and visits items in reverse.

**Theorem.** Visiting items in the reverse of the order they became final, rebuilding each item's
sum from the final values of its premises and propagating its cotangent through that sum alone,
gives the gradient of the goal's value in every input weight.

*Proof.* $v$ is a composition of the item sums along the order of the second pass, so the chain
rule gives the gradient as a sum over the uses of each value. Every use of $v(y)$ is in the sum of
an item that became final after $y$, so when $y$ is visited its cotangent has received every
term. The partial derivatives of an item's sum in its premises' values and in its weights are those
of the rebuilt sum, since it is the same function of the same arguments. QED

The pass enumerates each item's incoming instances again with the chart's backward join plan, so
its time is that of the forward pass, and its space is $O(V)$ beside the $P D$ elements of the
largest sum of one item. Neither pass drops a term because its value is zero at the current
weights: support is decided by the instances, not by numbers, so a derivative at an exact zero is
kept.

### Scalar work limits

An acyclic indexed `Weight` query with canonical `REAL` accepts `ResourceBudget(scalar_work=n)`
for matching rank-zero `float32` or `float64` inputs and cotangent. The ordinary indexed forward
pass charges one scalar addition after the first contribution to each item and one product for
each factor after the first in a rule application. A term's product can start only after all its
products fit. The total appears in `Evaluation.report().scalar_work`.

`Plan.gradient` shares the same allowance across the forward and reverse passes. In real
arithmetic each summand receives its conclusion's full cotangent. For an ordered product,
the reverse pass replays the prefix products and propagates through the multiplication chain.
At a multiplication $a b$ with cotangent $g$, it sends $g b$ to $a$ and $g a$ to $b$.
Different uses of an item or parameter each add their contribution to the same coordinate.
Consequently a currently zero weight does not remove its derivative. The meter charges replay,
cotangent products, and cotangent additions before they execute. This produces a first-order
gradient in the caller's floating dtype. Differentiating an externally constructed autograd
graph from a `Plan.run` result is outside its allowance.

Exhaustion raises `PlanRefused` with `budget-exhausted` before the next operation would exceed
the cap. No partial result is defined, so planning refuses a scalar work limit under the
`return-unestablished` policy. The scalar count excludes indexing, chart construction, and
tensor allocation. Parent counts and requested evidence account for retained provenance, while
workspace also includes values, indexes, and intermediate tensors. Acyclic planning refuses
iteration, state, element, byte, and time limits and refuses scalar work limits on other carriers
or executors. An explicit autograd request also refuses a scalar work limit. Linear cyclic plans
use algebra closure and require the default unlimited budget for both the generic and span
executors. The generic executor can report work after closure, and its planning refusal for a
requested limit occurs before the run.

The Newton solver charges each attempted certified or floating Newton step before it starts.
When this allowance runs out, the solver returns the last certified lower iterate and can still
attempt to certify its error with an upper bound. This certificate work counts toward the
solver's arithmetic report and leaves the iterate unchanged. The scalar work limit is checked at
settlement against the reported forward sums and products. A completed solve can thus exceed
that limit while still attaining its numerical accuracy. Newton planning refuses state, live
element, byte, and time limits before execution.

Height-bounded packed forests take the height as a semantic limit on derivations and require
the default compute budget. Proof listing has its own explicit proof and unfolded-node limits
through `fold_derivations` and `fold_derivations_many`.

## Variable elimination for weights

`plan(..., executor="eliminate")` selects variable elimination for a `Weight` query with
`Acyclic()` and `NoRetention()`. Each rule must have closed premises whose patterns can be
matched independently. Its premises must bind every index in its telescope. Side conditions
and resource limits are refused. The plan checks the [elimination laws][quivers.core.elimination.ELIMINATION_LAWS]
and orders the judgment families so that all premise families precede the conclusion family
of each rule. A family cycle is a planning error. The default planner still handles acyclicity
on the weaker condition that the grounded rule instances form an acyclic graph.

**Theorem.** Over finite input occurrences satisfying the declared families, the selected
plan computes the finite [semiring](https://en.wikipedia.org/wiki/Semiring) sum of all derivations of each item.

*Proof.* Proceed in family order. For each input item, add the weight of each occurrence.
For a nonconstant rule, build one relation for each premise position by matching the already
final items of its family. Each tuple of values for the premise's variables determines at
most one item by evaluating its pattern. Thus the natural join contains one row per compatible
binding. Its product contains one factor per premise occurrence. By induction each factor is
the sum of that item's derivations. Distributivity expands the product into one term for every
ordered choice of derivations, including independent choices when several premises use the
same item. The rule weight multiplies each term. Summing the rows within each free binding
and then adding the rule and input contributions gives the stated sum. A ground rule with
no premises contributes its weight once.

Each elimination step replaces only the factors containing the selected variable by their
joined product summed over that variable. Since the other factors do not depend on it,
distributivity preserves the result of summing the full join. The associative and commutative
laws allow this change to the order of sums and products. The implementation keeps rows at
the current numerical zero, so when a structurally present zero has a derivative in the
chosen algebra it still contributes that derivative. QED

The record gives each rule's greedy elimination order. For a fixed presentation, write
$I$ for occurrences and relation scans, $J$ for the work of the selected joins including the
final free output, $A$ for algebra operations, $V$ for result items, and $M$ for the largest
live set of factor and trie rows. Execution uses $O(I+J+A)$ work and $O(V+M)$ carrier cells
before accounting for the tape. If an algebra operation saves a bounded number of tensors
of at most $P$ elements, the tape uses $O(PA)$ elements. Refitting reuses each rule's query
and order and builds new weights, factor tables and tape. The record also accounts for
presentation compilation and leaves optimal order selection open. See [Joins](joins.md) for
the bag bounds and the scope of the InsideOut comparison.

`Evaluation.join_work` counts the selected bag traversals and final outputs. These counters
exclude relation construction and allocator memory. A three-way star with $N$ partners in
each relation for a given free value has $N^3$ joined bindings. The three partner sums each
take linear work before their product gives the value for that free binding.

### Comparison across refits

A single rule chooses one occurrence from each of three relations of
width $n$. All occurrences share the rule's hub index. The $n^3$
ordered proofs have total weight $Z=\prod_{a=1}^3\sum_i w_{a,i}$.
For log weights $\theta_{a,i}=\log w_{a,i}$, the derivative is
$w_{a,i}Z/\sum_j w_{a,j}$. The benchmark checks each executor against
these formulas at three successive parameter updates. Every executor
starts with the same weights and applies its own gradient at each update.

| Width | Engine | Refit ms | Provenance records | Peak Python KiB | Saved tape KiB |
| --- | --- | --- | --- | --- | --- |
| 4 | Explicit proofs | 0.11 | 64 | 2.6 | 3.6 |
| 4 | Indexed | 4.03 | 13 | 49.5 | 0.6 |
| 4 | Indexed with goal evidence | 4.94 | 269 | 73.3 | 0.6 |
| 4 | Dense contraction | 0.17 | 0 | 13.8 | 0.1 |
| 4 | Rule variable elimination | 5.24 | 0 | 43.1 | 0.1 |
| 8 | Explicit proofs | 0.32 | 512 | 9.3 | 28.2 |
| 8 | Indexed | 25.69 | 25 | 122.2 | 4.2 |
| 8 | Indexed with goal evidence | 32.24 | 2073 | 363.1 | 4.2 |
| 8 | Dense contraction | 0.17 | 0 | 13.8 | 0.2 |
| 8 | Rule variable elimination | 5.34 | 0 | 53.6 | 0.2 |
| 12 | Explicit proofs | 0.82 | 1728 | 28.8 | 94.8 |
| 12 | Indexed | 84.37 | 37 | 287.0 | 13.9 |
| 12 | Indexed with goal evidence | 105.57 | 6949 | 1419.2 | 13.9 |
| 12 | Dense contraction | 0.18 | 0 | 13.4 | 0.3 |
| 12 | Rule variable elimination | 5.77 | 0 | 64.1 | 0.3 |

The explicit arm enumerates ordered occurrence tuples. The dense arm
uses a tensor contraction. The indexed variants share the same rule plan.
The ordinary indexed arm reports one parent count for each derived item.
The evidence arm also counts one record for each retained edge and each
of its premise references. Elimination reuses the checked presentation
and contracts the independent variables before multiplying their sums.

Times are medians per refit across three warmed runs on one arm64 CPU
thread with PyTorch 2.15. They include the forward evaluation, backward
pass, and parameter update. Peak Python allocations and unique storage
saved for the busiest backward pass are measured in separate runs.
To reproduce the comparison, run `python tools/benchmark_deduction_plans.py`
from the repository checkout.

## Acyclicity by a measure {#proof-measure}

A presentation whose form graph has a cycle, like the span rules
$\mathrm{span}(A, i, j) \leftarrow \mathrm{span}(B, i, k), \mathrm{span}(C, k, j)$, may still
derive an acyclic hypergraph on every input it is meant for.
[`acyclicity_certificate`][quivers.stochastic.planning.acyclicity_certificate] proves this with a
[ranking function](https://en.wikipedia.org/wiki/Ranking_function): for each form $f$ of a cyclic
component $C$, a measure $\mu_f(x) = \sum_q a_{f,q} x_q$ over its natural-number arguments.

**Theorem.** Suppose that for every rule concluding a form of $C$ with premises of $C$ at
$\pi_1, \dots, \pi_m$ ($m \ge 1$), every assignment of natural numbers to its variables with
$\mu(\pi_l) \ge 1$ for all $l$ satisfies $\mu(\text{conclusion}) \ge 1$ and
$\mu(\text{conclusion}) \ge \mu(\pi_l) + 1$ for all $l$. Then in a run where every item of the
forms of $C$ has measure at least one, no item of $C$ lies on a cycle.

*Proof.* A cycle of the derived hypergraph runs through items whose forms lie on a cycle of the
form graph, so all in one component $C$. Each step of the cycle is an instance whose conclusion
and one of whose premises are consecutive items of the cycle, both in $C$, and every premise of
$C$ has measure at least one, so the conclusion's measure exceeds that premise's. Around the
cycle the measure strictly increases and returns to its start, a contradiction. QED

The hypothesis is checked by [Fourier-Motzkin
elimination](https://en.wikipedia.org/wiki/Fourier%E2%80%93Motzkin_elimination): each obligation
$g \ge 1$ under the facts $\mu(\pi_l) - 1 \ge 0$ and $x \ge 0$ for every variable is proved by
showing that adding $g \le 0$ leaves no real solution. A system with no real solution has no
natural one, so the check is sound; it ignores side conditions, which only remove instances. The
search tries coefficients in $\{-1, 0, 1\}$ on natural-number arguments, at most 4096
combinations per component, and keeps every measure it proves, as the alternatives of a
[`MeasureComponent`][quivers.stochastic.planning.MeasureComponent]. A component with none is not
thereby cyclic; its run still refuses a cycle by the counts. Unary rules among the forms of a
component, $\mathrm{span}(A, i, j) \leftarrow \mathrm{span}(B, i, j)$, make the conclusion's
measure equal a premise's, so no measure exists, which is right: such rules may form a cycle.

**Corollary (spans).** For the binary span rules the measure $j - i$ is proved: from
$k - i \ge 1$ and $j - k \ge 1$ follow $j - i \ge 2$, $j - i \ge (k - i) + 1$ and
$j - i \ge (j - k) + 1$. Every item has measure at least one when every input spans a nonempty
interval, $i < j$, since the conclusions of binary rules then do too; each
[`Evaluation`][quivers.stochastic.planning.Evaluation] reports in `certified` whether some proved
measure holds on all of its items. An input spanning an empty interval breaks the condition of
$j - i$, and a grammar with empty spans needs its own argument.

## Span plans

A presentation is in *span form* when it has one judgment family whose indices are a category, of
closed sorts of nullary constructors, and two natural numbers $i \le j$, and every rule is binary,
$A(i, j) \leftarrow B(i, k), C(k, j)$, unary, $A(i, j) \leftarrow B(i, j)$, or without premises;
a category argument may be a variable of its sort, which stands for each constructor.
[`span_grammar`][quivers.stochastic.span.span_grammar] finds the form or says why there is none.
When the query keeps no provenance and asks for a value, a support or a marginal, `plan` selects
the span executor, [`SPAN_ALGORITHM`][quivers.stochastic.planning.SPAN_ALGORITHM], and records
the two-pass executor as the alternative; with parent counts or a forest it selects the two-pass
or forest executor as before.

The schedule comes from the presentation: a binary rule's premises are strictly shorter than its
conclusion, so the cells of length $\ell$ are final once those of the shorter lengths are, and
[`span_inside`][quivers.stochastic.span.span_inside] computes all cells of one length at once.
For a cell $(i, i + \ell)$ and a premise pair $(B, C)$ it first sums over the split points,

$$
M_{BC}(i) = \bigoplus_{k} x(B, i, i + k) \otimes x(C, i + k, i + \ell),
$$

then each rule $r = (A \leftarrow B\,C)$ contributes $M_{BC}(i) \otimes w_r$ to $A$, and the
cell is closed under the unary rules, $x \otimes U^*$. Summing over $k$ before the rule is right
distributivity, $\bigoplus_k (a_k \otimes b_k) \otimes w = (\bigoplus_k a_k \otimes b_k) \otimes
w$, so the premises keep their order and the weight comes last, and the plan needs only an
[`OrderPreservingSemiring`][quivers.core.algebras.OrderPreservingSemiring]. No tensor over
categories, rules and split points together is formed: the work is $O(P n^3 + R n^2)$ for $P$
distinct premise pairs and $R$ rule instances, against $O(R n^3)$ for one instance at a time.
A side condition that reads the split point makes its rule a pair of its own; one that reads only
the span masks the rule's contribution. The unary closure is the algebra's star when the unary
rules have a cycle, which needs the linear cyclic contract, and otherwise each row
$U^*[b] = e_b \oplus U[b]\,U^*$ in an order that puts a category after those it derives, which
needs no star. Zeros are the algebra's own zeros, so a cell no derivation reaches is
$-\infty$ in the log semiring, and its derivative is zero. The cells reported are those some
derivation reaches when every input and rule is present, so a cell whose derivations all weigh zero
is reported, with the zero, as the two-pass executor reports it. The cost claim is
[`SPAN_WORK`][quivers.stochastic.planning.SPAN_WORK]; its optimality is unresolved for the reasons
of complexity claim Q3, and the run measures the counters of
[`SPAN_MEASURES`][quivers.stochastic.planning.SPAN_MEASURES].

Inputs over empty spans $(i, i)$ make categories *nullable*. Over each empty span the weights
solve $e = s \oplus e\,U \oplus \bigoplus_r e(B) \otimes e(C) \otimes w_r$, a polynomial system in the
categories; its strongly connected components are solved in order, a component without a cycle
by its constant and a linear one as $b M^*$ by the algebra's star, which needs the linear cyclic
contract. A nonlinear cycle of nullable categories is a monotone polynomial system: the span
executor refuses it, and the plan for the monotone polynomial contract solves it by Newton. A binary rule with an empty premise then joins the unary rules of its cell: $A(i, j)
\leftarrow B(i, j), C(j, j)$ is the step from $B$ to $A$ with weight $e_j(C) \otimes w$, and $A(i, j)
\leftarrow B(i, i), C(i, j)$ the step from $C$ with weight $e_i(B) \otimes w$, which moves $e_i(B)$
past the cell's value and so needs a commutative product. A cell with such steps is closed on its
own, and a cycle among its steps needs the linear cyclic contract and a star.

The support of a value is a separate observer plan,
[`SPAN_RECOGNITION_ALGORITHM`][quivers.stochastic.planning.SPAN_RECOGNITION_ALGORITHM], selected
for a support query when the algebra establishes zero-sum-freeness and the absence of zero
divisors, so that the support of a sum is the union of the supports and that of a product their
intersection. [`span_recognize`][quivers.stochastic.span.span_recognize] computes $M_{BC}(i)$ for
all pairs at once as the batched product of two 0-1 matrices over the split points, read as
$> 0$. Valiant (1975) recognizes in $O(\mathrm{BM}(n))$ for a fixed grammar, below this cubic
schedule, so its claim [`SPAN_RECOGNITION_WORK`][quivers.stochastic.planning.SPAN_RECOGNITION_WORK]
is not called optimal.

## Monotone polynomial plans

Under [`MonotonePolynomial`][quivers.qiec.contracts.MonotonePolynomial] the plan selects
[`NEWTON_ALGORITHM`][quivers.stochastic.planning.NEWTON_ALGORITHM]: the components of the derived
hypergraph are solved by decomposed Newton, as
[Cyclic systems](recursion.md#monotone-polynomial-systems) describes. The plan needs the
algebra's claim of a commutative product, and either of a
[`RealEmbedding`][quivers.core.algebras.RealEmbedding], for Newton with certified intervals, or
of an idempotent sum with a [`Star`][quivers.core.algebras.Star], for Newton that is exact after
as many steps as a component has items. The contract asks for at most a certified guarantee,
since no finite method computes a real solution exactly. Each run carries an [`AccuracyReport`][quivers.qiec.contracts.AccuracyReport]: the
certified bound of its widest interval in the contract's metric with that interval as the
certificate, or no guarantee with the conditioning where an upper end did not certify, why it
stopped (completed, or the iteration budget spent), and the implicit derivative when the spectral
radius at the solution is certified below one. [`Plan.settled`][quivers.stochastic.planning.Plan.settled]
and [`Plan.settled_gradient`][quivers.stochastic.planning.Plan.settled_gradient] settle the report
by the contract: they return the result when it meets the contract, refuse otherwise, or return it
as [`Unestablished`][quivers.qiec.contracts.Unestablished] when the contract says so.
[`Plan.run`][quivers.stochastic.planning.Plan.run] and
[`Plan.gradient`][quivers.stochastic.planning.Plan.gradient] return only established results, so
under a contract that returns unestablished values they refuse and name the settled methods. The cost claim
is [`NEWTON_WORK`][quivers.stochastic.planning.NEWTON_WORK].

## Refusals

| [`PlanRefusal`][quivers.stochastic.planning.PlanRefusal] | when |
|---|---|
| `inadmissible` | the contracts are inadmissible for the algebra's law claims, or the query names another presentation or retention |
| `recursion-without-executor` | the recursion contract is not acyclic |
| `open-premises` | a premise has hypotheses, which a chart of closed items does not derive |
| `observable-without-executor` | the observable does not survive aggregation, such as a fold that does not commute with sums: for alternatives $-1$ and $1$ the square of the sum is $0$ and the sum of the squares $2$ |
| `retention-without-executor` | the retention asks for more than parent counts |
| `budget-without-executor` | the requested limit, operand layout, or failure policy is outside the metered executor's domain |
| `budget-exhausted` | the next scalar arithmetic would exceed the declared allowance |
| `algebra` | a best derivation is asked of an algebra in which no term attains an item's value |
| `divergent` | a closure diverges, or a monotone polynomial component's [least fixed point](https://en.wikipedia.org/wiki/Least_fixed_point) is certified infinite |
| `cycle` | the inputs make the derived hypergraph cyclic, or the unary rules of a span plan have a cycle under the acyclic contract |

## References

- Eisner, J. (2023). Time-and-space-efficient weighted deduction. *Transactions of the Association
  for Computational Linguistics* 11, 960-973.
  [doi:10.1162/tacl_a_00588](https://doi.org/10.1162/tacl_a_00588)
- Valiant, L. G. (1975). General context-free recognition in less than cubic time. *Journal of
  Computer and System Sciences* 10(2), 308-315.
  [doi:10.1016/S0022-0000(75)80046-8](https://doi.org/10.1016/S0022-0000(75)80046-8)
- Kahn, A. B. (1962). Topological sorting of large networks. *Communications of the ACM* 5(11),
  558-562. [doi:10.1145/368996.369025](https://doi.org/10.1145/368996.369025)

::: quivers.stochastic.planning
