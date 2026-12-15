# Resampling and cluster inference

An experiment's [`null` clause](experiments.md#resampling-nulls) turns a statistic of the data
into a test whose validity rests only on a symmetry of the data's distribution, not on a
parametric model. This page states the tests it computes: the exact and Monte Carlo p-values, the
max-statistic correction for many tests at once, and the cluster statistics of
[`std.clusters`](../stdlib/clusters.qvr.md) that make a cluster-based permutation test of
sensor-by-time data one `null` clause.

## Group-invariance tests

Let $G$ be a finite group acting on the data $y$, and let the null hypothesis $H_0$ state that
$g y$ has the distribution of $y$ for every $g \in G$. Sign flips act on paired differences (or
one-sample data) symmetric about zero under $H_0$; permutations act on observations exchangeable
under $H_0$, such as the labels of two groups; permutations within blocks act on data exchangeable
only within blocks (subjects, runs); cyclic shifts act on series whose distribution is invariant
under rotation. [`std.resampling`](../stdlib/resampling.qvr.md) provides these groups as
`Group[E, m]` values, and any value of that type is a group to the `null` clause: its `size`, its
`identity`, `element(k)` enumerating each element once for $k = 0, \dots, |G| - 1$, and `random(u)`
mapping $m$ independent uniform variates to a uniformly distributed element.

For a statistic $T$ and observed value $t = T(y)$, the values $T(g y)$, $g \in G$, are
exchangeable with $t$ under $H_0$
([Hemerik and Goeman, 2018](https://doi.org/10.1007/s11749-017-0571-1)). When $|G|$ is at most
the clause's `draws`, every element is enumerated and

$$
p = \frac{1}{|G|} \sum_{g \in G} \mathbf{1}\bigl[T(g y) \ge t\bigr],
$$

which counts the identity, so $p \ge 1/|G|$ and $P(p \le \alpha) \le \alpha$ exactly. Otherwise
`draws` elements $g_1, \dots, g_N$ are drawn uniformly and independently, and

$$
p = \frac{1 + \sum_{i=1}^{N} \mathbf{1}\bigl[T(g_i y) \ge t\bigr]}{1 + N},
$$

which is valid at every $N$ because the observed value is one more exchangeable draw
([Phipson and Smyth, 2010](https://doi.org/10.2202/1544-6115.1585)). Comparisons allow a relative
error of 100 machine epsilons in $t$, as SciPy's `permutation_test` does, so an element that ties
the observed value in exact arithmetic is counted. `tail = "less"` negates the statistic.

The uniform variates are drawn from the clause's `seed` before any element is evaluated, so a
run is a deterministic function of the data, the statistic, the group, and the options, and the
size of a vectorized pass (`chunk`) does not change the result.

## Family-wise error

A statistic with entries $T_v$, $v \in V$ (channels, time points, voxels), is many tests at once.
The max-statistic procedure
([Westfall and Young, 1993](https://isbnsearch.org/isbn/9780471557616);
[Nichols and Holmes, 2002](https://doi.org/10.1002/hbm.1058)) compares each entry with the null
distribution of the largest entry,

$$
p^{\mathrm{FWE}}_v = \frac{1}{|G|} \sum_{g \in G}
    \mathbf{1}\Bigl[\max_{w \in V} T_w(g y) \ge t_v\Bigr]
$$

(and its Monte Carlo form). Rejecting every $v$ with $p^{\mathrm{FWE}}_v \le \alpha$ controls the
probability of any false rejection at $\alpha$ in the strong sense when the entries' joint null
distribution is invariant under $G$. The record holds each entry's uncorrected `p`, its `p_fwe`,
and the null of the maximum, `null_max`.

## Cluster statistics

Data on a grid, such as 64 channels by 500 time points, form a graph: nodes are the grid's
points and edges join neighbouring channels at one time and each channel to itself at the next
time. Given a statistic $t$ on the nodes and a threshold $h$, a *cluster* is a connected
component of the subgraph induced by $\{v : t_v > h\}$, and its *mass* is
$\sum_{v \in c} t_v$ ([Maris and Oostenveld, 2007](https://doi.org/10.1016/j.jneumeth.2007.03.024)).
A cluster's mass is a statistic of the whole cluster, and the max-statistic correction over the
largest cluster mass gives each cluster a family-wise p-value: the statistic of the `null` clause
is the mass of each node's cluster, `node_cluster_mass`, and its `p_fwe` at a node is the p-value
of that node's cluster.

The builtin `connected_components(mask, source, target)` labels each masked node with the least
node index in its component, and every other node with its own index. It runs min-label hooking
with pointer jumping ([Shiloach and Vishkin, 1982](https://doi.org/10.1016/0196-6774(82)90008-6))
on whole tensors: in each round the larger label at the ends of each masked edge is hooked to the
smaller, and labels are replaced by their own labels until nothing changes. A round that changes
nothing leaves the two ends of each masked edge with one label, and the least node of a component
labels itself, so the fixed point is the least-index labeling. Because labels are node indices,
`scatter_add` over the labels gives every cluster's mass and extent at once, and `gather` by the
labels reads a cluster's value back at its nodes. Every operation is batched over the leading
axes of the mask, so one pass labels the clusters of a batch of resampled statistics.

## Threshold-free cluster enhancement

A cluster statistic depends on the threshold $h$. Threshold-free cluster enhancement
([Smith and Nichols, 2009](https://doi.org/10.1016/j.neuroimage.2008.03.061)) integrates over it:

$$
\mathrm{TFCE}(v) = \int_0^{t_v} e_v(h)^{E}\, h^{H}\, dh,
$$

where $e_v(h)$ is the extent of the cluster containing $v$ at threshold $h$. `tfce` computes the
Riemann sum over increasing heights $h_1 < \dots < h_K$,

$$
\mathrm{TFCE}(v) \approx \sum_{j=1}^{K} (h_j - h_{j-1})\, e_v(h_j)^{E}\, h_j^{H}\,
    \mathbf{1}\bigl[t_v > h_j\bigr], \qquad h_0 = 0,
$$

which is the sum MNE-Python accumulates for a threshold grid starting above zero; the usual
powers are $E = 1/2$ and $H = 2$. The $K$ thresholds are one leading axis of the mask, so a single
call of `connected_components` labels the clusters at every height. As a `null` statistic, the
maximum of the enhanced map gives family-wise p-values at each node without choosing a threshold.

## A cluster-based permutation test

```qvr
import std.resampling
import std.clusters
open std.resampling
open std.clusters

export define keep(x : Real[Fin 20, Fin 1000], source : Int[Fin 1990], target : Int[Fin 1990]) : Real !{} =
    return x[0, 0]

export define masses[n : Nat, d : Nat, e : Nat](x : Real[Fin n, Fin d], s : Real[Fin n], threshold : Real, source : Int[Fin e], target : Int[Fin e]) : Real[Fin d] !{} =
    let z <- flip_rows[n, d](x, s)
    let m = mean(z, axis=0)
    let v = sum(square(z - for i : Fin n, j : Fin d. m[j]), axis=0) / (real(length(s)) - 1.0)
    let t = m / sqrt(v / real(length(s)))
    let c <- node_cluster_mass[d, e](t, threshold, source, target)
    return c

experiment clusters
    program keep
    data x <- "data/x.json"
    data source <- "data/source.json"
    data target <- "data/target.json"
    infer sample
    seed 1
    let flips <- sign_flips[20]()
    null mass(draws = 1000) over g in flips <- masses[20, 1000, 1990](x, g, 2.1, source, target)
```

Here `x` holds 20 subjects' differences at 1000 nodes (10 channels by 100 time points, flattened
with time fastest), and `source` and `target` list the 1990 edges of the graph: the 10 edges of
a ring of channels at each time point and the 990 edges joining each channel to itself at the
next time point. The one-sample
$t$ statistic of the sign-flipped data is thresholded at 2.1, each node gets its cluster's mass,
and the `null` clause draws 1000 of the $2^{20}$ sign flips. The record's `p_fwe` is the cluster
p-value at each node of a cluster, and `observed` its cluster mass. The same experiment with
`tfce` in place of `node_cluster_mass` is a TFCE test.
