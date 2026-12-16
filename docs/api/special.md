# Special functions

These tensor functions provide the Python interface to Quivers’ special functions and basis expansions. QVR users can find the corresponding operations in the [standard-library reference](../reference/stdlib/index.md).

## Incomplete beta and gamma functions

The regularized incomplete gamma and beta functions give the lower and upper tail probabilities. The logarithmic forms evaluate the tails directly. Shape and argument derivatives are available for tensor inputs.

::: quivers.special._incomplete
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - betainc
        - betaincc
        - gammainc
        - gammaincc
        - log_betainc
        - log_betaincc
        - log_gammainc
        - log_gammaincc

## Log-space and elementary functions

Use these functions to evaluate sums, differences, and complements in log space, or to evaluate products with a logarithm at its limiting values.

::: quivers.special._elementary
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - finite
        - lgamma1p
        - log1mexp
        - log1pexp
        - log_add
        - log_diff
        - log_sum
        - ndtr
        - xlog1py
        - xlogy

## Orthogonal polynomials and spherical harmonics

Pointwise functions evaluate one degree and order. Tables evaluate a range of degrees with the degree and order axes given by the function.

::: quivers.special._polynomials
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - assoc_legendre
        - assoc_legendre_normalized
        - assoc_legendre_table
        - bernstein
        - chebyshev_t
        - chebyshev_u
        - gegenbauer
        - hermite
        - hermite_e
        - jacobi
        - laguerre
        - legendre
        - legendre_table
        - sph_harm_real
        - sph_harm_real_table

## Gaussian quadrature

Each rule returns abscissae and weights for the integral under its named weight function.

::: quivers.special._quadrature
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - gauss_hermite
        - gauss_jacobi
        - gauss_laguerre
        - gauss_legendre

### Hermite quadrature weights {#quivers.special.HermiteKind}

`HermiteKind` selects the weight in [`gauss_hermite`][quivers.special._quadrature.gauss_hermite].
Use `"physicists"` for $e^{-x^2}$ and `"probabilists"` for $e^{-x^2/2}$.

## Spline and trigonometric bases

Each basis returns a column axis after the point axes. Spline knots are shared across the points of a call.

::: quivers.special._bsplines
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - bernstein_basis
        - fourier_basis

::: quivers.special.bspline_basis

::: quivers.special.cyclic_bspline_basis

::: quivers.special.ispline_basis

::: quivers.special.mspline_basis

::: quivers.special.natural_spline_basis

## Higher derivatives of the log gamma function

The order is a nonnegative integer. The remaining argument may be a batch of points.

::: quivers.special._polygamma
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - polygamma

## Iteration errors

::: quivers.special._iterate.NonConvergence
