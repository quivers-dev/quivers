# Differential equations

QVR integrates ordinary and stochastic differential equations with two builtin kernels, `odeint` and `sdeint`. Each takes the equation's coefficients as function values, the initial state, and the times at which the solution is wanted, and returns the state at every one of those times. The steps between the times run inside one kernel call ([`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec]), on the reference machine and on the compiled runtime alike, so a program that integrates over five thousand steps has a checked term whose size does not depend on the number of steps. The integrators of [`std.ode`](../stdlib/ode.qvr.md) and [`std.sde`](../stdlib/sde.qvr.md) are instances of the two kernels.

```qvr
record Oscillator {pos : Real, vel : Real}

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

define growth(x0 : Real[Fin 1], ts : Real[Fin 5]) : Real[Fin 5, Fin 1] !{} =
    return odeint(logistic, x0, ts, method="tsit5", rtol=1e-8, atol=1e-10)

define swing(k : Real, ts : Real[Fin 3]) : Oscillator[Fin 3] !{} =
    return odeint(spring, {pos = 1.0, vel = 0.0}, ts, method="rk4", adaptive=false, substeps=8)
where
    define spring(t : Real, s : Oscillator) : Oscillator !{} =
        return {pos = s.vel, vel = 0.0 - k * s.pos}
```

## Ordinary differential equations

`odeint(f, x0, ts)` solves the [initial value problem](https://en.wikipedia.org/wiki/Initial_value_problem)

$$
x'(t) = f(t, x(t)), \qquad x(t_0) = x_0,
$$

and returns $(x(t_0), x(t_1), \ldots, x(t_{m-1}))$ stacked along a new leading axis, so row 0 is `x0`. The times are strictly monotone, increasing or decreasing; a call whose times are not is aborted with `ode:times`.

| Operand | Type | Meaning |
| --- | --- | --- |
| `f` | `Real * S -> S` | the vector field, a pure function of the time and the state |
| `x0` | `S` | the state at `ts[0]` |
| `ts` | `Real[Fin m]` | the requested times |
| `delays` (optional) | `Real[Fin n, Fin n]` | conduction delays between the coordinates of a vector state ([Delays](#delays)) |

The result has type `S[Fin m]`. The state `S` is `Real`, a real tensor `Real[A, ..., Fin n]`, or a record or product whose fields are real tensors, nested to any depth: the kernel flattens the state to one vector for the integrator and rebuilds every row in the state's shape, so the field reads and writes the record's fields by name. `f` may be a computation's name, a local function of a `where` block (which may capture the enclosing define's parameters), or any function value; the tensors it captures are passed to the integrator as explicit parameters, so gradients reach them.

### Methods

Every method is a [Butcher tableau](https://en.wikipedia.org/wiki/Butcher_tableau) $(A, b, c)$, and one integrator runs them all ([`quivers.ode`][quivers.ode]). A step of size $h$ from $(t, x)$ computes the stages

$$
k_i = f\Big(t + c_i h,\; x + h \sum_{j < i} a_{ij} k_j\Big), \qquad x_{\text{next}} = x + h \sum_i b_i k_i .
$$

| `method` | Order | Embedded error estimate | Source |
| --- | --- | --- | --- |
| `euler` | 1 | none | forward Euler |
| `midpoint` | 2 | none | explicit midpoint |
| `heun` | 2 | none | explicit trapezoidal rule |
| `ralston` | 2 | none | Ralston's minimum-error method |
| `rk4` | 4 | none | the classical Runge-Kutta method |
| `rk38` | 4 | none | Kutta's 3/8 rule |
| `bosh3` | 3 | order 2 | [Bogacki and Shampine (1989)](https://doi.org/10.1016/0893-9659(89)90079-7) |
| `dopri5` | 5 | order 4 | [Dormand and Prince (1980)](https://doi.org/10.1016/0771-050X(80)90013-3) |
| `tsit5` | 5 | order 4 | [Tsitouras (2011)](https://doi.org/10.1016/j.camwa.2011.06.002) |
| `ros34pw3` | 3 | order 2 | Rosenbrock W-method ROS34PW3 of [Rang and Angermann (2005)](https://doi.org/10.1007/s10543-005-0035-y) |
| `rodas5p` | 5 | order 4 | Rosenbrock method Rodas5P of [Steinebach (2023)](https://doi.org/10.1007/s10543-023-00967-x) |

The two [Rosenbrock methods](https://en.wikipedia.org/wiki/Rosenbrock_methods) are for [stiff](https://en.wikipedia.org/wiki/Stiff_equation) equations. Each stage solves a linear system with the matrix $I - h\gamma J$, where $J = \partial f / \partial x$ is the field's Jacobian at the step's start, taken by automatic differentiation; the matrix is factored once per step by LU with partial pivoting, as the [`solve`](linear-algebra.md) builtin factors it. A singular matrix aborts the call with `ode:singular`.

### Fixed and adaptive steps

With `adaptive=false` the integrator takes `substeps` equal steps over every interval between consecutive times; the method's order is the order of its global error in the step size.

With `adaptive=true` (the default, which needs a method with an embedded estimate) the integrator chooses its own steps. Each step computes the solution $x_{\text{next}}$ and the embedded solution $\hat x_{\text{next}}$ of the lower order $q$, and measures the error in the scaled [root mean square](https://en.wikipedia.org/wiki/Root_mean_square) norm

$$
\lVert e \rVert = \sqrt{\frac{1}{n} \sum_{i} \left( \frac{x_{\text{next},i} - \hat x_{\text{next},i}}{\mathrm{atol} + \mathrm{rtol} \max(\lvert x_i \rvert, \lvert x_{\text{next},i} \rvert)} \right)^2 } .
$$

A step with $\lVert e \rVert \le 1$ is accepted. Either way the next step is $h \cdot \min(10, \max(0.2, 0.9 \lVert e \rVert^{-1/(q+1)}))$, kept below $h$ after a rejection ([Hairer, Nørsett and Wanner, 1993](https://doi.org/10.1007/978-3-540-78862-1), section II.4). The steps are not tied to the requested times: the solution at a requested time inside a step is read from the method's [dense output](https://en.wikipedia.org/wiki/Dense_output), its own interpolant for `dopri5` and `tsit5` and the cubic [Hermite interpolant](https://en.wikipedia.org/wiki/Cubic_Hermite_spline) of the step's end points and slopes otherwise. The last requested time is reached exactly.

The state of the integrator has a fixed shape whatever the number of steps it takes. `max_steps` bounds the number of attempted steps, and a call that would exceed it is aborted with `ode:max-steps` rather than run on; a step that falls below the resolution of the times is aborted with `ode:step-underflow`, and a state that leaves the reals with `ode:non-finite`. `first_step` sets the first step's size; at its default of 0 the size is chosen from the field's scale at the initial state (Hairer, Nørsett and Wanner, 1993, section II.4).

| Option | Default | Meaning |
| --- | --- | --- |
| `method` | `"dopri5"` | the tableau |
| `adaptive` | `true` | choose the steps by the error estimate |
| `substeps` | `1` | equal steps per interval, when not adaptive |
| `rtol`, `atol` | `1e-6`, `1e-9` | the relative and absolute tolerances |
| `max_steps` | `100000` | the bound on attempted steps |
| `first_step` | `0.0` | the first step's size, 0 to choose it |
| `gradient` | `"direct"` | `"direct"` or `"adjoint"` ([Gradients](#gradients)) |

### Gradients

With `gradient="direct"` the gradient flows back through every arithmetic operation of every step. This is exact for the computed solution, differentiates any number of times, and holds every step's intermediate values in memory.

With `gradient="adjoint"` the integration runs without recording its operations, and the gradient is computed by the [adjoint method](https://en.wikipedia.org/wiki/Adjoint_state_method) ([Chen et al., 2018](https://doi.org/10.48550/arXiv.1806.07366)). For a loss $L$ with $g_k = \partial L / \partial x(t_k)$, the adjoint $a(t)$ solves, backward from $a(t_{m-1}) = g_{m-1}$,

$$
a'(t) = -a(t)^\top \frac{\partial f}{\partial x}(t, x(t)),
$$

jumping by $g_k$ at every requested time, and

$$
\frac{\partial L}{\partial x_0} = a(t_0), \qquad
\frac{\partial L}{\partial \theta} = \int_{t_0}^{t_{m-1}} a(t)^\top \frac{\partial f}{\partial \theta}\, dt, \qquad
\frac{\partial L}{\partial t_k} = g_k^\top f(t_k, x(t_k)) \quad (k \ge 1),
$$

with $\partial L / \partial t_0 = -a(t_0^+)^\top f(t_0, x_0)$, where $\theta$ is every tensor the field captures. The state, the adjoint and the integral are integrated together backward over each interval from the forward solution stored at the interval's end, so the memory does not grow with the number of steps. The backward pass uses the forward method, except that a Rosenbrock method is replaced by ROS34PW3, a W-method whose order holds with the block-diagonal approximation of the joint system's Jacobian. The adjoint gradient agrees with the direct gradient to the integration's tolerance, not exactly, and it is a first derivative: differentiating it again aborts with `ode:adjoint-order`.

### Delays

A system whose coordinate $i$ feels coordinate $j$ after a conduction delay $D_{ij}$,

$$
x_i'(t) = f_i\big(t, x_1(t - D_{i1}), \ldots, x_n(t - D_{in})\big),
$$

is a [delay differential equation](https://en.wikipedia.org/wiki/Delay_differential_equation). `odeint(f, x0, ts, delays)` integrates its first-order approximation: expanding each delayed state as $x_j(t - D_{ij}) \approx x_j(t) - D_{ij} x_j'(t)$ and the field to first order gives the ordinary differential equation

$$
x'(t) = (I + D \circ J)^{-1} f(t, x(t)), \qquad J = \frac{\partial f}{\partial x},
$$

with $\circ$ the entrywise product. This is the delay approximation of the dynamic causal models of evoked responses ([David et al., 2006](https://doi.org/10.1016/j.neuroimage.2005.10.045)). It keeps the state finite dimensional, so every method applies, and it is accurate while $\lVert D \circ J \rVert$ stays well below one. The state is a vector, and `delays` is square over its coordinates.

## Stochastic differential equations

`sdeint(f, g, x0, ts, z)` integrates the [stochastic differential equation](https://en.wikipedia.org/wiki/Stochastic_differential_equation)

$$
dX_t = f(t, X_t)\, dt + g(t, X_t)\, dW_t, \qquad X_{t_0} = x_0,
$$

driven by the standard normal innovations `z`, and returns the state at every time in `ts`, row 0 being `x0`. Step $k$, of size $h_k$, reads row $k$ of `z`: the Brownian increment over the step is $\Delta W_k = \sqrt{h_k}\, z_k$. Given `z`, the path is a deterministic and differentiable function of `x0`, of the times and of every tensor the coefficients capture.

| Operand | Type | Meaning |
| --- | --- | --- |
| `f` | `Real * S -> S` | the drift |
| `g` | `Real * S -> S` (diagonal noise), or `Real * S -> S[Fin d]` for general noise, row `j` the response to motion `j` | the diffusion |
| `x0` | `S` | the state at `ts[0]` |
| `ts` | `Real[Fin m]` | the requested times, increasing |
| `z` | `Real[Fin k, Fin d]`, or `Real[Fin k, Fin 2, Fin d]` for a scheme of strong order 3/2 | one row per step, `k = (m - 1) * substeps` |

With `noise="diagonal"` (the default) there is one Brownian motion per coordinate, $d = n$, and the diffusion multiplies the increments entrywise; with `noise="general"`, $d$ motions enter through $g(t, x)$, whose row $j$ is the response to motion $j$, so the increment is $\sum_j g_j(t, x)\, \Delta W_{k,j}$.

| `scheme` | Strong order | Noise | Source |
| --- | --- | --- | --- |
| `euler_maruyama` | 1/2 (1 for additive noise) | any | [Kloeden and Platen (1992)](https://doi.org/10.1007/978-3-662-12616-5), section 10.2 |
| `milstein` | 1 | diagonal, or commutative general | Kloeden and Platen (1992), section 10.3 |
| `platen` | 1 | diagonal | Kloeden and Platen (1992), section 11.1 |
| `heun` | 1 (Stratonovich) | diagonal | the stochastic trapezoidal rule |
| `sriw1` | 3/2 | diagonal | [Rößler (2010)](https://doi.org/10.1137/09076636X) |
| `sra1` | 3/2 | additive (`additive=true`) | Rößler (2010) |

A strong order $\gamma$ bounds the mean error of the path at a fixed time by a constant times $h^\gamma$ when every scheme is driven by the same Brownian path. The Milstein correction reads the diffusion's derivative $\partial g_i / \partial x_i$, taken by automatic differentiation; Platen's scheme replaces it by a difference of the diffusion at a supporting state. A scheme of order 3/2 reads two normals per motion per step: `z[k, 0]` gives the increment, and `z[k, 1]` gives the part of the iterated integral $\int_{t_k}^{t_{k+1}} (W_s - W_{t_k})\, ds$ that the increment leaves, so that

$$
\int_{t_k}^{t_{k+1}} (W_s - W_{t_k})\, ds = \tfrac{1}{2} h_k^{3/2} \Big( z_{k,0} + \tfrac{1}{\sqrt 3} z_{k,1} \Big).
$$

### Ito and Stratonovich

`calculus` chooses how the equation is read: `"ito"` (the default) or `"stratonovich"`. Each scheme integrates the calculus it is native to, `heun` the [Stratonovich](https://en.wikipedia.org/wiki/Stratonovich_integral) equation and the others the [Ito](https://en.wikipedia.org/wiki/It%C3%B4_calculus) equation; an equation in the other calculus is converted by the drift correction

$$
f_{\text{Ito}}(t, x) = f_{\text{Strat}}(t, x) + \tfrac{1}{2} \sum_{j} \big(\partial_x g_{\cdot j}\big)\, g_{\cdot j}(t, x),
$$

whose derivatives are taken by automatic differentiation, so the two calculi give the same law for the same equation.

| Option | Default | Meaning |
| --- | --- | --- |
| `scheme` | `"euler_maruyama"` | the scheme |
| `noise` | `"diagonal"` | `"diagonal"` or `"general"` |
| `calculus` | `"ito"` | `"ito"` or `"stratonovich"` |
| `additive` | `false` | declare that the diffusion does not depend on the state |
| `substeps` | `1` | equal steps per interval |

A call whose scheme does not apply to its noise is refused when the module is checked, with `kernel:sdeint:noise`; innovations of the wrong shape with `kernel:sdeint:innovations`.

### Sampling, observing and inferring a path

A program makes the path a latent by drawing its innovations with the `Random` effect, and computing the path from them:

```qvr
object Step : FinSet 20
object Time : FinSet 21
object One : FinSet 1

define drift(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return 1.5 * (0.5 - x)

define path(sigma : Real, x0 : Real[Fin 1], ts : Real[Fin 21], z : Real[Fin 20]) : Real[Fin 21, Fin 1] !{} =
    return sdeint(drift, volatility, x0, ts, map(z, w -> [w]))
where
    define volatility(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
        return 0.0 * x + sigma

object Values : Real 1

program ou(ts : Real[Fin Time], x0 : Real[Fin 1]) : One -> Values
    let sigma <- sample HalfNormal(scale=1.0)
    let z : Step <- sample Normal(loc=0.0, scale=1.0)
    let xs <- path(sigma, x0, ts, z)
    let level = map(xs, row -> row[0])
    observe y : Time <- Normal(loc=level, scale=0.1)
    return sigma
```

This is the *non-centred* form of the latent path. The site `z` holds independent standard normals whatever the drift and the diffusion, and the path is their image under the integrator, so the posterior over `z` keeps the geometry of its prior when the data say little about the path. The *centred* form would draw each state from its transition, $x_{k+1} \sim \mathrm{Normal}(x_k + h_k f(t_k, x_k),\; \sqrt{h_k}\, g(t_k, x_k))$ for Euler-Maruyama. The two are the same model: for diagonal noise the map from $z$ to the path is triangular, with Jacobian determinant $\prod_{k,i} \sqrt{h_k}\, g_i(t_k, x_k)$, so the centred log density of a path is the non-centred one minus $\sum_{k,i} \log\big(\sqrt{h_k}\, g_i(t_k, x_k)\big)$. But the centred posterior couples the scale $g$ to the states it scales (the funnel of a hierarchical model), which gradient-based samplers traverse poorly, while the non-centred posterior does not. The non-centred form also extends past Euler-Maruyama, since every scheme here is a deterministic function of the same innovations, where the transitions of a higher-order scheme have no closed-form density.

## Runtimes and targets

```mermaid
flowchart LR
    A["odeint / sdeint call"] --> B["checked TensorKernel"]
    B --> C["reference machine"]
    B --> D["compiled runtime"]
    C --> E["quivers.ode integrator"]
    D --> E
    B --> F["transpile targets: refused"]
```

On both machines the kernel calls the integrators of [`quivers.ode`][quivers.ode]. The field is traced once and replayed at every stage of every step ([`FlatField`][quivers.qiec.kernel_functions.FlatField]), and the whole integration is one call of the compiled runtime's traced graph, replayed on new values of the initial state, the times and the captured tensors. A function operand is the body the kernel runs, under the binder of its argument: elimination keeps it in place rather than converting it to a closure, so the first-order module passed to the runtimes holds it as a lambda. No transpile target declares a spelling for either kernel, so a program that integrates a differential equation is refused by every target when it is transpiled.
