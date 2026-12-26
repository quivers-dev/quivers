# Axes, order statistics, and compaction

QVR's axis builtins reduce, scan, order, index, cut, and compact a tensor along any one of its axes. Each is a tensor kernel ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]) with a shape rule the checker applies, one batched PyTorch implementation that both the reference machine and the compiled runtime run ([`quivers.qiec.axis_kernels`][quivers.qiec.axis_kernels]), a statement of its derivative, and a spelling or a refusal for each transpile target. This page states each builtin's type, the value it computes, its derivative, and how it fails.

```qvr
object N : FinSet 5

define rm(x : Real[Fin N], y : Real[Fin N]) : Real * Real !{} =
    let slopes = factor i : N, j : N in (y[j] - y[i]) / select(i == j, 1.0, x[j] - x[i])
    let others = factor i : N, j : N in i != j
    let kept = compact(others, slopes, capacity=4)
    let slope = median(median(kept.values))
    let intercept = median(y - slope * x)
    return (slope, intercept)
```

This is [Siegel's repeated-median regression](https://doi.org/10.1093/biomet/69.1.242): for each point, the median of the slopes to every other point, then the median of those medians. `compact` drops the diagonal of the slope matrix, which compares a point with itself, and keeps the four other slopes of each row. On $x = (0, 1, 2, 3, 4)$ and $y = (0, 1, 2, 3, 40)$ it returns slope $1$ and intercept $0$: the outlier moves one slope in each row, and no median.

## Axis arguments

An axis is a named static argument, `axis=k`, whose value is an integer literal or a static `Nat` binder. A negative `k` counts from the last axis, so on a tensor of rank $r$ the axes $k$ and $k - r$ are the same axis. The checker stores the negative form in the checked term, which keeps the axis in place when the compiled runtime adds leading axes for runs or positions, and it makes `sum(x, axis=0)` and `sum(x, axis=-3)` one term with one content hash on a rank-3 `x`. Without `axis`, a builtin acts on the last axis; a call that names no axis keeps the term it has always had, so the reductions and scans that existed before keep their content hashes.

An axis outside the operand's rank is refused when the module is checked, with the code `kernel:<builtin>:axis`.

## Catalogue

Write `T[..., n, ...]` for a tensor whose chosen axis has extent $n$, and $x_1, \ldots, x_n$ for the entries along it at one position of the other axes.

### Reductions

Each reduction removes the axis.

| Builtin | Value |
| --- | --- |
| `sum(x, axis=k)` | $\sum_i x_i$; zero on an empty axis |
| `prod(x, axis=k)` | $\prod_i x_i$; one on an empty axis |
| `mean(x, axis=k)` | $\frac{1}{n} \sum_i x_i$ |
| `max(x, axis=k)`, `min(x, axis=k)` | $\max_i x_i$, $\min_i x_i$ |
| `amax(x, axis=k)`, `amin(x, axis=k)` | the same values, with the derivative shared among ties |
| `argmax(x, axis=k)`, `argmin(x, axis=k)` | the `Int` position of the first greatest or least entry |
| `logsumexp(x, axis=k)` | $\log \sum_i e^{x_i}$; $-\infty$ on an empty axis |
| `var(x, axis=k, correction=1)` | $\frac{1}{n - c} \sum_i (x_i - \bar x)^2$ with $c$ the correction |
| `std(x, axis=k, correction=1)` | the square root of `var` |
| `median(x, axis=k)` | the middle order statistic, or the mean of the two middle ones when $n$ is even |

### Scans and orderings

Each keeps the operand's shape.

| Builtin | Value at position $j$ |
| --- | --- |
| `cumsum`, `cumprod` | $\sum_{i \le j} x_i$, $\prod_{i \le j} x_i$ |
| `cummax`, `cummin` | $\max_{i \le j} x_i$, $\min_{i \le j} x_i$ |
| `flip` | $x_{n + 1 - j}$ |
| `softmax`, `softmin`, `log_softmax` | $e^{x_j} / \sum_i e^{x_i}$, the softmax of $-x$, and its log |
| `normalize` | $x_j / \sum_i x_i$ |
| `sort(x, axis=k, descending=false)` | the $j$-th entry in ascending order, or descending |
| `argsort(x, axis=k, descending=false)` | the `Int` position of that entry |
| `glu(x, axis=k)` | the [gated linear unit](https://doi.org/10.48550/arXiv.1612.08083) $a_j \, \sigma(b_j)$ of the two halves $a$, $b$ of the axis, whose extent must be an even literal |

Sorting is stable in both directions: equal entries keep their order, so `argsort` is a function of its operand.

### Order statistics

`quantile(x, q, axis=k)` is the linear interpolation of order statistics, definition 7 of [Hyndman and Fan](https://doi.org/10.1080/00031305.1996.10473566) and NumPy's default. With $x_{(0)} \le \cdots \le x_{(n-1)}$ the sorted entries, $h = q (n - 1)$ and $j = \lfloor h \rfloor$,

$$
Q(q) = x_{(j)} + (h - j)\,\bigl(x_{(j+1)} - x_{(j)}\bigr).
$$

A `Real` level removes the axis; a level vector `Real[Fin m]` replaces it with the level's axis. The level is an operand, so it may be computed. `median` is $Q(1/2)$.

`topk(x, k=c, axis=a, largest=true)` keeps the $c$ largest entries, from the largest, or with `largest=false` the $c$ smallest, from the smallest. It returns the record `{indices, values}`, whose axis $a$ has extent $c$; ties keep the order of their positions. The count `k` is a static option at most the axis's extent, refused with `kernel:topk:k` otherwise.

`pairwise_slope_medians(x, y)` takes aligned real vectors of finite coordinates. At position $i$ it takes the median of $(y_j - y_i)/(x_j - x_i)$ over all $j$ with $x_j \ne x_i$. It averages the two central slopes when there are an even number. Fewer than two distinct source readings produce `slope-medians:distinct`. The tensor path differentiates through the selected slopes, with nonunique derivatives at coincident source readings or ties at the selected ranks.

### Indexing and segments

| Builtin | Type | Value |
| --- | --- | --- |
| `gather(x, index, axis=k)` | `T[..., n, ...], Int[..., m, ...] -> T[..., m, ...]` | $x_{\mathrm{index}_i}$ along the axis, the other axes matched |
| `scatter_add(t, index, v, axis=k)` | `T[..., n, ...], Int[S], T[S] -> T[..., n, ...]` | $t$ with each $v_i$ added at position $\mathrm{index}_i$ |
| `segment_sum(v, ids, count=c, axis=k)` | `T[..., m, ...], Int[Fin m] -> T[..., c, ...]` | $\sum_{i : \mathrm{ids}_i = s} v_i$ at segment $s$ |
| `segment_max`, `segment_min` | as `segment_sum` | the greatest or least member, or the least or greatest value of the element type for an empty segment ($\mp\infty$ for reals) |

A segment reduction groups the entries of one axis by an id computed at run time into a static number of segments, the form a cluster statistic takes: `segment_sum(mass, cluster, count=n)` totals each cluster's mass.

### Windows and joins

`slice(x, start, length, axis=k)` keeps `length` consecutive entries from `start`. The length is static. The start is an `Int` computed at run time, or a tensor of starts of shape $S$, which yields one window per start with $S$ leading the result. `concat(a, b, ..., axis=k)` joins two to sixty-four tensors whose other axes agree into one whose axis $k$ ranges over the [sum](finite-axes.md#sum-axes) of theirs, `A + B + ...`. A `slice` whose bounds are both integer literals, and a `concat` without `axis` of parts of literal sizes, are written as selections at fixed positions.

### Ordered window reductions

`ordered_window_sum(starts, stops, weights, queries, scale, low, high, held, initial, basis)` takes three real vectors over one event axis, a real query vector, three real scalars, a Boolean mode, and either one real initial vector over a basis axis or a matrix of such vectors indexed by the query axis. The pure function `basis` maps one real lag to a vector over that basis axis. The result has the query axis followed by the basis axis.

For each query $q$ and event $i$, let $u_i = (q - \mathrm{starts}_i)\times\mathrm{scale}$. In point mode (`held=false`), an event contributes $\mathrm{weights}_i\,\mathrm{basis}(u_i)$ when $\mathrm{low}\le u_i\le\mathrm{high}$. The stop column only fixes the event axis in this mode. In held mode (`held=true`), let $l_i = (q - \mathrm{stops}_i)\times\mathrm{scale}$. If $u_i > \mathrm{low}$ and $l_i < \mathrm{high}$, the event contributes its weight times the difference between `basis` at $\min(u_i,\mathrm{high})$ and at $\max(l_i,\mathrm{low})$. Pass the antiderivative as `basis` to integrate a response over a held interval. For nonnegative scale, callers can check that starts precede stops and that the support bounds are ordered before invoking the reduction.

Each query starts at the shared vector or its own row of `initial` and adds contributions in event-axis order. To process a stream in batches, pass the result of one batch as the initial matrix for the next. This preserves the order of floating-point additions across the batch boundary. The callback runs only on supported point lags or clipped held endpoints. A query with no supported events keeps its initial row. The floating-point runtime differentiates the gathered values and the callback over the selected support. At a support boundary the discrete selection can change. The exact rational runtime and transpile targets refuse this builtin.

```qvr
define counts() : Real[Fin 2, Fin 1] !{} =
    let starts = [0.0, 1.0]
    let queries = [0.5, 1.5]
    let constant = lag -> [1.0]
    return ordered_window_sum(starts, starts, [2.0, 3.0], queries, 1.0, 0.0, 1.0, false, [0.0], constant)
```

`counts()` returns `[[2.0], [3.0]]`.

### Interpolation

`interpolate(grid, coords, padding=p, order="linear")` reads a grid at real coordinates. The grid's first $d$ axes are sampled, where $d$ is the extent of the coordinates' last axis, and its remaining axes are carried as channels: `grid : Real[A_1, ..., A_d, C...]` and `coords : Real[P..., Fin d]` give `Real[P..., C...]`. A coordinate counts in index units, so $k$ is the $k$-th grid point. The `linear` order is the tensor-product ([multilinear](https://en.wikipedia.org/wiki/Multilinear_interpolation)) rule: with $u = \lfloor c \rfloor$ and $t = c - u$ at a point $c$,

$$
f(c) = \sum_{\epsilon \in \{0, 1\}^d} \Bigl( \prod_{i=1}^{d} t_i^{\epsilon_i} (1 - t_i)^{1 - \epsilon_i} \Bigr)\, g[u + \epsilon].
$$

The `nearest` order reads the closest grid point, rounding a half to even. Padding is required: `border` clamps each coordinate into the grid, and `zeros` reads every grid point outside it as zero. On one to three sampled axes the linear rule runs on PyTorch's fused grid sampler, and on more axes on the sum above.

### Compaction

`compact(mask, values, capacity=c)` moves the entries a mask keeps to the front, in their order. The mask is `Bool[S..., Fin n]` and the values `T[S..., Fin n, U...]`; the result is the record `{count, valid, values}` with `values : T[S..., Fin c, U...]` zero past the kept entries, `count : Int[S...]` the number kept, and `valid : Bool[S..., Fin c]` whether each slot holds a kept entry. Slot $s$ holds the entry $i$ with $\sum_{j < i} \mathrm{mask}_j = s$; this is a prefix sum and a scatter, linear in $n$.

`filter(xs, x -> p, capacity=c)` is `compact(map(xs, x -> p), xs, capacity=c)` over the leading axis. A `filter` without a capacity has a result length the type cannot state, and it is refused with a message that suggests the capacity.

`runs(labels, capacity=c)` is the [run-length encoding](https://en.wikipedia.org/wiki/Run-length_encoding) of the last axis: a run is a maximal stretch of equal consecutive labels. It returns the record `{count, lengths, starts, valid, values}`, each run's first position, its length, and its label in slots of extent $c$, with the number of runs and the validity of each slot. A real label compares with `==`, so each NaN is a run of its own.

## Failure

A call that does not fit its rule is refused when the module is checked, with a code of the form `kernel:<builtin>:<reason>`:

| Code | Meaning |
| --- | --- |
| `kernel:<builtin>:axis` | the axis is outside the operand's rank, or two axes that must agree do not |
| `kernel:<builtin>:rank` | an operand has too few axes |
| `kernel:<builtin>:element` | an operand of the wrong element type, such as a real `index` or a Boolean `sort` |
| `kernel:<builtin>:empty` | a reduction without an identity over an axis of extent zero |
| `kernel:<builtin>:ids` | segment ids that are not one `Int` per entry of the axis |
| `kernel:topk:k`, `kernel:slice:length` | a count or length outside the axis |
| `kernel:glu:extent` | an axis whose extent is not an even literal |
| `kernel:interpolate:coords` | more coordinates than the grid has axes |
| `kernel:compact:mask` | a mask that is not `Bool`, or does not lead the values' shape |

A check of the data aborts the run before any entry is read at a bad position:

| Code | Raised when |
| --- | --- |
| `tensor-index:range` | a `gather` or `scatter_add` position, or a segment id, is outside its axis |
| `tensor-slice:range` | a window starts before the axis or ends past it |
| `tensor-quantile:level` | a quantile level is outside $[0, 1]$ |
| `tensor-compact:capacity` | more entries are kept than the capacity holds, by `compact` or a `filter` |
| `tensor-runs:capacity` | there are more runs than the capacity holds |

On the reference machine the run fails with the code ([`ExecutionFailure`][quivers.qiec.execution.ExecutionFailure], whose `diagnostic.code` holds it). The compiled runtime raises [`TensorKernelAbort`][quivers.qiec.axis_kernels.TensorKernelAbort], a [`KernelAbort`][quivers.qiec.tensor_kernels.KernelAbort] carrying the same code. When a density is evaluated at many positions at once, the check is made at each position, and only a position that fails is refused.

## Derivatives

Reverse-mode derivatives are those of the PyTorch operations each kernel is written with. Where the value is not differentiable, the kernel fixes which one-sided derivative it takes:

| Builtin | Derivative |
| --- | --- |
| `max`, `min` | passed to the first of tied entries |
| `cummax`, `cummin` | at each position, passed to the latest entry so far equal to the running extreme |
| `amax`, `amin`, `segment_max`, `segment_min` | shared equally among tied entries |
| `median`, `quantile` | passed to the one or two order statistics $Q$ interpolates, with weights $1 - (h - j)$ and $h - j$; in the level, $(n - 1)(x_{(j+1)} - x_{(j)})$ |
| `sort`, `topk` | passed to the entry each output came from |
| `gather`, `slice`, `compact` | added into the entries read, zero elsewhere |
| `interpolate` (`linear`) | in the grid, the corner weights; in the coordinates, piecewise linear, one-sided at grid points, and zero where `border` clamps |
| `interpolate` (`nearest`) | in the grid only |
| `argmax`, `argmin`, `argsort`, `runs` positions and lengths | none: their results are integers |

The derivative of a likelihood passes through these kernels and through the foreign handlers that score it: the enumeration of a `marginalize` head on the compiled runtime, a deduction's search handler, and a handler a user's [runtime provider](effects-and-handlers.md#foreign-handlers-and-providers) implements in Python.

## Transpilation

A target renders a builtin only if its library computes the same value on batched operands with the same options; the axis and the other options are passed by keyword. The table lists the spellings; every other target, and every builtin without an entry, refuses the call by name, quoting the kernel's declaration.

| Builtin | Pyro | NumPyro |
| --- | --- | --- |
| `sum`, `prod`, `mean` (with `axis`) | `torch.sum`, `torch.prod`, `torch.mean` | `jnp.sum`, `jnp.prod`, `jnp.mean` |
| `logsumexp` (with `axis`) | `torch.logsumexp` | `jax.scipy.special.logsumexp` |
| `amax`, `amin` | `torch.amax`, `torch.amin` | `jnp.max`, `jnp.min` |
| `argmax`, `argmin` | `torch.argmax`, `torch.argmin` | `jnp.argmax`, `jnp.argmin` |
| `var`, `std` | `torch.var`, `torch.std` (`correction`) | `jnp.var`, `jnp.std` (`ddof`) |
| `median` | `torch.quantile` at `q=0.5` | `jnp.median` |
| `cumsum` (with `axis`), `cumprod` | `torch.cumsum`, `torch.cumprod` | `jnp.cumsum`, `jnp.cumprod` |
| `flip` | `torch.flip` | `jnp.flip` |
| `sort` (with `axis`) | | `jnp.sort` (stable) |
| `argsort` | `torch.argsort` (stable) | `jnp.argsort` (stable) |
| `softmax`, `log_softmax` (with `axis`) | `torch.softmax`, `torch.log_softmax` | `jax.nn.softmax`, `jax.nn.log_softmax` |
| `softmin` | `torch.nn.functional.softmin` | |
| `glu` | `torch.nn.functional.glu` | `jax.nn.glu` |
| `gather`, `scatter_add` | `torch.gather`, `torch.scatter_add` | |

`max`, `min` and `sort` along an axis are not spelled for Pyro, because the torch functions return a pair of values and positions. `topk` is not spelled because neither library orders ties by position, and the segment reductions, `quantile`, windows at run-time starts, `interpolate`, `compact`, and `runs` have no library function that computes them with the same rules. The programs that use them run on the reference machine and the compiled runtime.

## Extending the catalogue

The axis builtins are the catalogue module `quivers.qiec.kernels.axis`, read through the registry ([`TENSOR_KERNELS`][quivers.qiec.kernels.TENSOR_KERNELS]) like the [dense linear-algebra builtins](linear-algebra.md#extending-the-catalogue). A builtin that already had a term of its own (`sum`, `cumsum`, `sort`, `softmax` and the rest) reaches its axis form through an internal kernel of the same family, named `<builtin>_axis`, which the checker selects when the call names an axis.
