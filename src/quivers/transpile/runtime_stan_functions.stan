functions {
  int qvr_observation_status(int x) {
    if (x < -1 || x > 2) reject("observation_status requires integer codes -1, 0, 1, or 2");
    return x;
  }
  real qvr_interval_upper(real lower_endpoint, real upper_endpoint) {
    if (is_nan(lower_endpoint) || is_nan(upper_endpoint) || is_inf(upper_endpoint) || upper_endpoint <= lower_endpoint) reject("interval_upper requires a finite upper endpoint greater than its lower endpoint");
    return upper_endpoint;
  }

  real qvr_positive_parameter(real x) {
    if (is_nan(x) || is_inf(x) || x <= 0) reject("positive_parameter requires a finite strictly positive real");
    return x;
  }


  real qvr_log_probability(real x) {
    if (is_nan(x) || is_inf(x) || x < 0 || x > 1) reject("log_probability requires a finite real in [0,1]");
    return x == 0 ? negative_infinity() : log(x);
  }
  real qvr_log1mexp(real x) {
    if (is_nan(x) || x > 0) reject("log1mexp requires a nonpositive real");
    return x == 0 ? negative_infinity() : log1m_exp(x);
  }
  real qvr_log_ndtr(real x) {
    if (is_nan(x)) reject("log_ndtr requires a real other than NaN");
    if (x == positive_infinity()) return 0;
    if (x == negative_infinity()) return negative_infinity();
    if (abs(x) > 2.5) {
      real magnitude = abs(x);
      real denominator = magnitude;
      real tail;
      for (j in 1:96) {
        denominator = magnitude + (97 - j) / denominator;
      }
      tail = -0.5 * magnitude * magnitude - 0.9189385332046727 - log(denominator);
      return x < 0 ? tail : log1m_exp(tail);
    }
    // The erfc branch is well-conditioned here and keeps its exact derivative.
    return log(0.5 * erfc(-x / sqrt(2.0)));
  }

  real qvr_normal_interval_log_mass(real mu, real sigma, real lo, real hi) {
    if (is_nan(lo) || is_nan(hi)) reject("interval endpoints must not be NaN");
    if (is_nan(mu) || is_inf(mu)) reject("Normal location must be finite");
    if (is_nan(sigma) || is_inf(sigma) || sigma <= 0) reject("Normal scale must be finite and positive");
    if (lo >= hi) return negative_infinity();
    if (lo == negative_infinity()) {
      if (hi == positive_infinity()) return 0.0;
      return qvr_log_ndtr((hi - mu) / sigma);
    }
    if (hi == positive_infinity()) return qvr_log_ndtr((mu - lo) / sigma);
    {
      real a = (lo - mu) / sigma;
      real b = (hi - mu) / sigma;
      real width = (hi - lo) / sigma;
      // Integrate directly when subtracting nearly equal tails loses digits.
      if (width > 0 && width < 0.01 / (1 + fmax(abs(a), abs(b)))) {
        array[4] real nodes = {0.1834346424956498, 0.5255324099163290,
                              0.7966664774136267, 0.9602898564975363};
        array[4] real weights = {0.3626837833783620, 0.3137066458778873,
                                0.2223810344533745, 0.1012285362903763};
        real half_width = width / 2;
        real midpoint = a + half_width;
        vector[8] terms;
        for (i in 1:4) {
          terms[i] = log(weights[i]) + std_normal_lpdf(midpoint - half_width * nodes[i]);
          terms[i + 4] = log(weights[i]) + std_normal_lpdf(midpoint + half_width * nodes[i]);
        }
        return log(width) - log(2.0) + log_sum_exp(terms);
      }
      if (a <= 0 && b >= 0)
        return log(0.5 * (erf(b / sqrt(2.0)) - erf(a / sqrt(2.0))));
      if (a > 0) return log_diff_exp(qvr_log_ndtr(-a), qvr_log_ndtr(-b));
      return log_diff_exp(qvr_log_ndtr(b), qvr_log_ndtr(a));
    }
  }

  real qvr_truncated_normal_lpdf(real y, real mu, real sigma, real lo, real hi) {
    if (y < lo || y > hi || lo >= hi) return negative_infinity();
    return normal_lpdf(y | mu, sigma) - qvr_normal_interval_log_mass(mu, sigma, lo, hi);
  }

  real qvr_normal_interval_log_density(real y, real mu, real sigma, real lo, real hi) {
    if (is_nan(lo) || is_nan(hi)) reject("interval endpoints must not be NaN");
    if (y < lo || y > hi || lo > hi) return negative_infinity();
    return normal_lpdf(y | mu, sigma);
  }

  real qvr_normalized_log_mass(real raw_mass, real normalizer) {
    if (is_inf(normalizer) || is_nan(normalizer)) reject("Normalize requires finite positive mass");
    return raw_mass - normalizer;
  }

  real kumaraswamy_lpdf(real y, real a, real b) {
    return log(a) + log(b) + (a - 1) * log(y) + (b - 1) * log1m(y ^ a);
  }
  real kumaraswamy_rng(real a, real b) {
    real u = uniform_rng(0, 1);
    return (1 - (1 - u) ^ (1 / b)) ^ (1 / a);
  }
  // Continuous Bernoulli (Loaiza-Ganem & Cunningham, NeurIPS 2019,
  // https://arxiv.org/abs/1907.06845). Stan ships no built-in, so
  // the renderer grafts these helpers when an IR sample / observe /
  // marginalize uses the ContinuousBernoulli family.
  //
  // The log normalizing constant C(p) = 2 * atanh(1 - 2p) / (1 - 2p)
  // is unstable near p = 0.5; the implementation mirrors PyTorch's
  // `ContinuousBernoulli._cont_bern_log_norm`: a fourth-order Taylor
  // expansion around 0.5 takes over when |p - 0.5| <= 0.001, and the
  // analytic form is used otherwise. The closed-form ``log_norm``
  // expression below matches the PyTorch one term-for-term.
  real continuous_bernoulli_log_norm(real p) {
    real half_gap = p - 0.5;
    if (abs(half_gap) <= 0.001) {
      real x2 = half_gap * half_gap;
      return log(2.0) + (4.0 / 3.0 + 104.0 / 45.0 * x2) * x2;
    }
    real abs_log_diff = abs(log1m(p) - log(p));
    if (p <= 0.5) {
      return log(abs_log_diff) - log1m(2.0 * p);
    }
    return log(abs_log_diff) - log(2.0 * p - 1.0);
  }
  real continuous_bernoulli_lpdf(real y, real p) {
    return continuous_bernoulli_log_norm(p)
      + y * log(p) + (1 - y) * log1m(p);
  }
  // Sample via the inverse-CDF. The Taylor branch around p = 0.5
  // degenerates to ``u`` itself (the uniform on (0, 1) is the
  // limiting distribution at p = 0.5); the analytic branch matches
  // PyTorch's `icdf`.
  real continuous_bernoulli_rng(real p) {
    real u = uniform_rng(0, 1);
    if (abs(p - 0.5) <= 0.001) {
      return u;
    }
    return (log1p(-p + u * (2.0 * p - 1.0)) - log1m(p))
      / (log(p) - log1m(p));
  }
  // Logit-normal density on (0, 1): Y = inv_logit(X) with
  // X ~ Normal(mu, sigma). Stan ships no built-in logit_normal, so
  // the renderer grafts these helpers when an IR sample / observe /
  // marginalize uses the LogitNormal family. The change-of-variables
  // Jacobian d/dy logit(y) = 1 / (y (1 - y)) contributes the
  // -log(y) - log1m(y) term.
  real logit_normal_lpdf(real y, real mu, real sigma) {
    return normal_lpdf(logit(y) | mu, sigma) - log(y) - log1m(y);
  }
  real logit_normal_rng(real mu, real sigma) {
    return inv_logit(normal_rng(mu, sigma));
  }
  // Log-Gamma density on the real line: Y = log(G) with
  // G ~ Gamma(a, r), so log p(y) = a (log r + y) - r exp(y) - lgamma(a),
  // exact for every finite y. The sampler stays in log space through
  // the shape augmentation G = G' U^(1 / a) with G' ~ Gamma(a + 1, 1)
  // and U ~ Uniform(0, 1) (Marsaglia and Tsang 2000), so a small shape
  // never forms a Gamma draw that underflows.
  real log_gamma_lpdf(real y, real a, real r) {
    return a * (log(r) + y) - exp(y + log(r)) - lgamma(a);
  }
  real log_gamma_rng(real a, real r) {
    return log(gamma_rng(a + 1, 1)) + log(uniform_rng(0, 1)) / a - log(r);
  }
  // Logit-Beta density on the real line: X = logit(P) with
  // P ~ Beta(a, b), so log p(x) = a log_inv_logit(x)
  // + b log1m_inv_logit(x) - lbeta(a, b), exact for every finite x
  // where scoring inv_logit(x) under a Beta saturates. A draw is the
  // difference of two unit-rate log-Gamma draws.
  real logit_beta_lpdf(real x, real a, real b) {
    return a * log_inv_logit(x) + b * log1m_inv_logit(x) - lbeta(a, b);
  }
  real logit_beta_rng(real a, real b) {
    return log_gamma_rng(a, 1) - log_gamma_rng(b, 1);
  }
  // Matrix-normal density for X in R^{p x n} with mean M, row
  // covariance U (p x p, SPD), and column covariance V (n x n, SPD):
  //
  //   log p(X | M, U, V) = -0.5 * (
  //       n * p * log(2 pi)
  //     + n * log|U|
  //     + p * log|V|
  //     + tr(V^{-1} (X - M)' U^{-1} (X - M))
  //   )
  //
  // Equivalent to vec(X) ~ MultiNormal(vec(M), V (x) U). Stan ships
  // no built-in matrix-variate normal, so the renderer grafts this
  // helper when an IR sample / observe uses the MatrixNormal family.
  real matrix_normal_lpdf(matrix X, matrix M, matrix U, matrix V) {
    int p = rows(X);
    int n = cols(X);
    matrix[p, n] D = X - M;
    matrix[p, n] U_inv_D = mdivide_left_spd(U, D);
    matrix[n, n] quad = D' * U_inv_D;
    real trace_term = trace(mdivide_left_spd(V, quad));
    real log_det_U = log_determinant_spd(U);
    real log_det_V = log_determinant_spd(V);
    return -0.5 * (n * p * log(2 * pi())
                   + n * log_det_U
                   + p * log_det_V
                   + trace_term);
  }
  // Sample via the Cholesky-factor reconstruction
  //   X = M + L_U Z L_V'
  // where Z is p x n with iid standard-normal entries and L_U L_U' = U,
  // L_V L_V' = V.
  matrix matrix_normal_rng(matrix M, matrix U, matrix V) {
    int p = rows(M);
    int n = cols(M);
    matrix[p, p] L_U = cholesky_decompose(U);
    matrix[n, n] L_V = cholesky_decompose(V);
    matrix[p, n] Z;
    for (i in 1:p) {
      for (j in 1:n) {
        Z[i, j] = std_normal_rng();
      }
    }
    return M + L_U * Z * L_V';
  }

  // The dense linear-algebra builtins, on the arrays the program holds:
  // each converts its operands to Stan's matrix and vector types, applies
  // the library function, and converts the result back. A self-adjoint
  // operand is read from its lower triangle, as the builtin reads it.
  // Options arrive by position after the operands: a Boolean as 1 or 0,
  // a named choice as its code.
  matrix qvr_lower_symmetric(array[,] real a) {
    return symmetrize_from_lower_tri(to_matrix(a));
  }
  array[,] real qvr_transpose(array[,] real a) {
    return to_array_2d(to_matrix(a)');
  }
  // A real entry is its own conjugate.
  array[,] real qvr_adjoint(array[,] real a) {
    return to_array_2d(to_matrix(a)');
  }
  array[,] real qvr_diag(array[] real v) {
    return to_array_2d(diag_matrix(to_vector(v)));
  }
  array[] real qvr_diagonal(array[,] real a) {
    return to_array_1d(diagonal(to_matrix(a)));
  }
  real qvr_trace(array[,] real a) {
    return trace(to_matrix(a));
  }
  array[,] real qvr_outer(array[] real u, array[] real v) {
    return to_array_2d(to_vector(u) * to_row_vector(v));
  }
  // The structural builtins on complex tables, entry by entry.
  array[,] complex qvr_transpose(array[,] complex a) {
    array[size(a[1]), size(a)] complex out;
    for (i in 1:size(a)) {
      for (j in 1:size(a[1])) {
        out[j, i] = a[i, j];
      }
    }
    return out;
  }
  array[,] complex qvr_adjoint(array[,] complex a) {
    array[size(a[1]), size(a)] complex out;
    for (i in 1:size(a)) {
      for (j in 1:size(a[1])) {
        out[j, i] = conj(a[i, j]);
      }
    }
    return out;
  }
  array[,] complex qvr_diag(array[] complex v) {
    array[size(v), size(v)] complex out = rep_array(to_complex(0, 0), size(v), size(v));
    for (k in 1:size(v)) {
      out[k, k] = v[k];
    }
    return out;
  }
  array[] complex qvr_diagonal(array[,] complex a) {
    array[min(size(a), size(a[1]))] complex out;
    for (k in 1:size(out)) {
      out[k] = a[k, k];
    }
    return out;
  }
  complex qvr_trace(array[,] complex a) {
    complex total = to_complex(0, 0);
    for (k in 1:min(size(a), size(a[1]))) {
      total += a[k, k];
    }
    return total;
  }
  array[,] complex qvr_outer(array[] complex u, array[] complex v) {
    array[size(u), size(v)] complex out;
    for (i in 1:size(u)) {
      for (j in 1:size(v)) {
        out[i, j] = u[i] * v[j];
      }
    }
    return out;
  }
  array[,] complex qvr_kron(array[,] complex a, array[,] complex b) {
    int m = size(a);
    int n = size(a[1]);
    int p = size(b);
    int q = size(b[1]);
    array[m * p, n * q] complex out;
    for (i in 1:m) {
      for (j in 1:n) {
        for (k in 1:p) {
          for (l in 1:q) {
            out[(i - 1) * p + k, (j - 1) * q + l] = a[i, j] * b[k, l];
          }
        }
      }
    }
    return out;
  }
  array[,] real qvr_kron(array[,] real a, array[,] real b) {
    int m = size(a);
    int n = size(a[1]);
    int p = size(b);
    int q = size(b[1]);
    array[m * p, n * q] real out;
    for (i in 1:m) {
      for (j in 1:n) {
        for (k in 1:p) {
          for (l in 1:q) {
            out[(i - 1) * p + k, (j - 1) * q + l] = a[i, j] * b[k, l];
          }
        }
      }
    }
    return out;
  }
  array[,] real qvr_cholesky(array[,] real a) {
    return to_array_2d(cholesky_decompose(qvr_lower_symmetric(a)));
  }
  array[] real qvr_solve(array[,] real a, array[] real b) {
    return to_array_1d(mdivide_left(to_matrix(a), to_vector(b)));
  }
  array[,] real qvr_solve(array[,] real a, array[,] real b) {
    return to_array_2d(mdivide_left(to_matrix(a), to_matrix(b)));
  }
  // The triangle a triangular solve reads, as the lower triangle Stan's
  // triangular divisions read: the matrix itself for a lower factor, its
  // transpose for an upper one, with ones on the diagonal for a unit one.
  matrix qvr_triangle(array[,] real a, int is_lower, int is_unit) {
    matrix[size(a), size(a)] t = to_matrix(a);
    if (!is_lower) {
      t = t';
    }
    if (is_unit) {
      for (k in 1:size(a)) {
        t[k, k] = 1;
      }
    }
    return t;
  }
  // a x = b with the lower triangle t of a, or with t the transpose of an
  // upper triangle, where x' = b' inv(t).
  matrix qvr_triangle_solve(matrix t, int is_lower, matrix b) {
    if (is_lower) {
      return mdivide_left_tri_low(t, b);
    }
    return mdivide_right_tri_low(b', t)';
  }
  array[] real qvr_triangular_solve(
      array[,] real a, array[] real b, int is_lower, int is_unit) {
    return to_array_1d(qvr_triangle_solve(
        qvr_triangle(a, is_lower, is_unit), is_lower, to_matrix(to_vector(b))));
  }
  array[,] real qvr_triangular_solve(
      array[,] real a, array[,] real b, int is_lower, int is_unit) {
    return to_array_2d(qvr_triangle_solve(
        qvr_triangle(a, is_lower, is_unit), is_lower, to_matrix(b)));
  }
  // (l l') x = b from the factor l, or l the transpose of an upper factor:
  // l y = b, then l' x = y as x' = y' inv(l).
  matrix qvr_factor_solve(array[,] real factor, int is_lower, matrix b) {
    matrix[size(factor), size(factor)] l = qvr_triangle(factor, is_lower, 0);
    return mdivide_right_tri_low(mdivide_left_tri_low(l, b)', l)';
  }
  array[] real qvr_cholesky_solve(array[,] real factor, array[] real b, int is_lower) {
    return to_array_1d(qvr_factor_solve(factor, is_lower, to_matrix(to_vector(b))));
  }
  array[,] real qvr_cholesky_solve(
      array[,] real factor, array[,] real b, int is_lower) {
    return to_array_2d(qvr_factor_solve(factor, is_lower, to_matrix(b)));
  }
  array[,] real qvr_inverse(array[,] real a) {
    return to_array_2d(inverse(to_matrix(a)));
  }
  real qvr_det(array[,] real a) {
    return determinant(to_matrix(a));
  }
  real qvr_logdet_pd(array[,] real a) {
    return log_determinant_spd(qvr_lower_symmetric(a));
  }
  array[] real qvr_eigvalsh(array[,] real a) {
    return to_array_1d(eigenvalues_sym(qvr_lower_symmetric(a)));
  }
  array[] real qvr_eigh_values(array[,] real a) {
    return to_array_1d(eigenvalues_sym(qvr_lower_symmetric(a)));
  }
  array[,] real qvr_eigh_vectors(array[,] real a) {
    return to_array_2d(eigenvectors_sym(qvr_lower_symmetric(a)));
  }
  array[] real qvr_svdvals(array[,] real a) {
    return to_array_1d(singular_values(to_matrix(a)));
  }
  // Householder QR as LAPACK's geqrf computes it: each column's reflection
  // maps it to beta e1 with beta = -sign(alpha) |x|, and a column already
  // zero below the diagonal is left unreflected, so the factors match the
  // runtime's signs. Returns the reflected matrix: r in its upper
  // triangle and, below the diagonal, each reflection's vector after its
  // leading 1; qvr_householder_tau gives each reflection's scale.
  matrix qvr_householder(matrix a) {
    int m = rows(a);
    int n = cols(a);
    matrix[m, n] r = a;
    for (k in 1:min(m, n)) {
      real alpha = r[k, k];
      real below = k < m ? norm2(r[(k + 1):m, k]) : 0;
      if (below == 0) {
        continue;
      }
      real beta = -(alpha >= 0 ? 1 : -1) * hypot(alpha, below);
      vector[m - k + 1] v;
      v[1] = 1;
      if (k < m) {
        v[2:(m - k + 1)] = r[(k + 1):m, k] / (alpha - beta);
      }
      if (k < n) {
        r[k:m, (k + 1):n] -= ((beta - alpha) / beta) * v * (v' * r[k:m, (k + 1):n]);
      }
      r[k, k] = beta;
      if (k < m) {
        r[(k + 1):m, k] = v[2:(m - k + 1)];
      }
    }
    return r;
  }
  vector qvr_householder_tau(matrix a) {
    int m = rows(a);
    int n = cols(a);
    vector[min(m, n)] tau = rep_vector(0, min(m, n));
    matrix[m, n] r = a;
    for (k in 1:min(m, n)) {
      real alpha = r[k, k];
      real below = k < m ? norm2(r[(k + 1):m, k]) : 0;
      if (below == 0) {
        continue;
      }
      real beta = -(alpha >= 0 ? 1 : -1) * hypot(alpha, below);
      vector[m - k + 1] v;
      v[1] = 1;
      if (k < m) {
        v[2:(m - k + 1)] = r[(k + 1):m, k] / (alpha - beta);
      }
      tau[k] = (beta - alpha) / beta;
      if (k < n) {
        r[k:m, (k + 1):n] -= tau[k] * v * (v' * r[k:m, (k + 1):n]);
      }
    }
    return tau;
  }
  // The product of a QR factorization's reflections, all its m columns.
  matrix qvr_householder_q(matrix a) {
    int m = rows(a);
    int n = cols(a);
    matrix[m, n] r = qvr_householder(a);
    vector[min(m, n)] tau = qvr_householder_tau(a);
    matrix[m, m] q = identity_matrix(m);
    for (j in 1:min(m, n)) {
      int k = min(m, n) - j + 1;
      if (tau[k] != 0) {
        vector[m - k + 1] v;
        v[1] = 1;
        if (k < m) {
          v[2:(m - k + 1)] = r[(k + 1):m, k];
        }
        q[k:m, k:m] -= tau[k] * v * (v' * q[k:m, k:m]);
      }
    }
    return q;
  }
  array[,] real qvr_qr_q(array[,] real a, int mode) {
    matrix[size(a), size(a)] q = qvr_householder_q(to_matrix(a));
    int k = min(size(a), size(a[1]));
    if (mode == 2) {
      return to_array_2d(q);
    }
    matrix[size(a), k] leading = q[:, 1:k];
    return to_array_2d(leading);
  }
  array[,] real qvr_qr_r(array[,] real a, int mode) {
    int m = size(a);
    int n = size(a[1]);
    int k = min(m, n);
    matrix[m, n] r = qvr_householder(to_matrix(a));
    for (j in 1:n) {
      for (i in (j + 1):m) {
        r[i, j] = 0;
      }
    }
    if (mode == 2) {
      return to_array_2d(r);
    }
    // The leading rows as a matrix of their own: to_array_2d reads its
    // argument's storage, which a block of rows does not lay out whole.
    matrix[k, n] top = r[1:k, :];
    return to_array_2d(top);
  }
  // The sign and log magnitude of the determinant through the QR
  // factorization: each reflection has determinant -1 and r's diagonal
  // carries the rest, with no product that can overflow.
  real qvr_slogdet_sign(array[,] real a) {
    matrix[size(a), size(a)] m = to_matrix(a);
    matrix[size(a), size(a)] r = qvr_householder(m);
    vector[size(a)] tau = qvr_householder_tau(m);
    real sign = 1;
    for (k in 1:size(a)) {
      sign *= r[k, k] > 0 ? 1 : (r[k, k] < 0 ? -1 : 0);
      if (tau[k] != 0) {
        sign = -sign;
      }
    }
    return sign;
  }
  real qvr_slogdet_logabs(array[,] real a) {
    matrix[size(a), size(a)] r = qvr_householder(to_matrix(a));
    return sum(log(abs(diagonal(r))));
  }
  // An orthonormal basis of the whole space whose leading columns are the
  // orthonormal columns of u: u, then the trailing columns of the full
  // Q of u's QR factorization, which span u's orthogonal complement.
  matrix qvr_completed(matrix u) {
    int m = rows(u);
    int k = cols(u);
    if (k == m) {
      return u;
    }
    return append_col(u, qvr_householder_q(u)[:, (k + 1):m]);
  }
  array[,] real qvr_svd_u(array[,] real a, int full) {
    matrix[size(a), min(size(a), size(a[1]))] u = svd_U(to_matrix(a));
    if (full) {
      return to_array_2d(qvr_completed(u));
    }
    return to_array_2d(u);
  }
  array[] real qvr_svd_s(array[,] real a, int full) {
    return to_array_1d(singular_values(to_matrix(a)));
  }
  array[,] real qvr_svd_v(array[,] real a, int full) {
    matrix[size(a[1]), min(size(a), size(a[1]))] v = svd_V(to_matrix(a));
    if (full) {
      return to_array_2d(qvr_completed(v));
    }
    return to_array_2d(v);
  }
  // The pseudo-inverse keeps the singular values above rtol times the
  // largest, and inverts them.
  matrix qvr_pseudo_inverse(matrix a, real rtol) {
    vector[min(rows(a), cols(a))] s = singular_values(a);
    vector[num_elements(s)] kept = rep_vector(0, num_elements(s));
    for (k in 1:num_elements(s)) {
      if (s[k] > rtol * s[1]) {
        kept[k] = 1 / s[k];
      }
    }
    return svd_V(a) * diag_pre_multiply(kept, svd_U(a)');
  }
  array[,] real qvr_pinv(array[,] real a, real rtol, int hermitian) {
    if (hermitian) {
      return to_array_2d(qvr_pseudo_inverse(qvr_lower_symmetric(a), rtol));
    }
    return to_array_2d(qvr_pseudo_inverse(to_matrix(a), rtol));
  }
  array[] real qvr_lstsq(array[,] real a, array[] real b, real rtol) {
    return to_array_1d(qvr_pseudo_inverse(to_matrix(a), rtol) * to_vector(b));
  }
  array[,] real qvr_lstsq(array[,] real a, array[,] real b, real rtol) {
    return to_array_2d(qvr_pseudo_inverse(to_matrix(a), rtol) * to_matrix(b));
  }
  int qvr_matrix_rank(array[,] real a, real rtol) {
    vector[min(size(a), size(a[1]))] s = singular_values(to_matrix(a));
    int rank = 0;
    for (k in 1:num_elements(s)) {
      if (s[k] > rtol * s[1]) {
        rank += 1;
      }
    }
    return rank;
  }
  // A negative power is the power of the inverse.
  array[,] real qvr_matrix_power(array[,] real a, int n) {
    matrix[size(a), size(a)] m = to_matrix(a);
    if (n >= 0) {
      return to_array_2d(matrix_power(m, n));
    }
    return to_array_2d(matrix_power(inverse(m), -n));
  }
  array[,] real qvr_expm(array[,] real a) {
    return to_array_2d(matrix_exp(to_matrix(a)));
  }
  // A function of a symmetric positive-definite matrix applies the
  // function to its eigenvalues in its eigenbasis.
  matrix qvr_spectral(matrix a, vector values) {
    matrix[rows(a), cols(a)] basis = eigenvectors_sym(a);
    return basis * diag_post_multiply(basis, values)';
  }
  array[,] real qvr_logm_spd(array[,] real a) {
    matrix[size(a), size(a)] m = qvr_lower_symmetric(a);
    return to_array_2d(qvr_spectral(m, log(eigenvalues_sym(m))));
  }
  array[,] real qvr_sqrtm_spd(array[,] real a) {
    matrix[size(a), size(a)] m = qvr_lower_symmetric(a);
    return to_array_2d(qvr_spectral(m, sqrt(eigenvalues_sym(m))));
  }
  array[,] real qvr_powm_spd(array[,] real a, real p) {
    matrix[size(a), size(a)] m = qvr_lower_symmetric(a);
    return to_array_2d(qvr_spectral(m, pow(eigenvalues_sym(m), p)));
  }
  // The norm of order p: the largest or smallest magnitude for an
  // infinite order, the count of nonzero entries for order zero, and
  // (sum |v|^p)^(1/p) otherwise.
  real qvr_vector_norm(array[] real v, real p) {
    vector[size(v)] x = abs(to_vector(v));
    if (is_inf(p)) {
      return p > 0 ? max(x) : min(x);
    }
    if (p == 0) {
      real count = 0;
      for (k in 1:size(v)) {
        count += x[k] != 0;
      }
      return count;
    }
    return pow(sum(pow(x, p)), 1 / p);
  }
  // A matrix norm by the code of its order: 1 fro, 2 nuc, 3 and 4 the
  // largest and smallest column sum of magnitudes, 5 and 6 the largest and
  // smallest singular value, 7 and 8 the largest and smallest row sum.
  real qvr_norm_of(matrix a, int order) {
    if (order == 1) {
      return sqrt(sum(square(a)));
    }
    if (order == 2) {
      return sum(singular_values(a));
    }
    if (order == 3 || order == 4) {
      row_vector[cols(a)] sums = rep_row_vector(1, rows(a)) * abs(a);
      return order == 3 ? max(sums) : min(sums);
    }
    if (order == 5 || order == 6) {
      vector[min(rows(a), cols(a))] s = singular_values(a);
      return order == 5 ? s[1] : s[num_elements(s)];
    }
    vector[rows(a)] rows_sums = abs(a) * rep_vector(1, cols(a));
    return order == 7 ? max(rows_sums) : min(rows_sums);
  }
  real qvr_matrix_norm(array[,] real a, int order) {
    return qvr_norm_of(to_matrix(a), order);
  }
  // The condition number: the ratio of extreme singular values for the
  // orders 2 and -2, and otherwise the norm of the matrix times the norm
  // of its inverse.
  real qvr_cond(array[,] real a, int order) {
    matrix[size(a), size(a[1])] m = to_matrix(a);
    if (order == 5 || order == 6) {
      vector[min(rows(m), cols(m))] s = singular_values(m);
      real ratio = s[1] / s[num_elements(s)];
      return order == 5 ? ratio : 1 / ratio;
    }
    return qvr_norm_of(m, order) * qvr_norm_of(inverse(m), order);
  }

  // The builtins Stan computes on complex tables through its Hermitian
  // eigendecomposition and its singular value decomposition. A Hermitian
  // operand is read from its lower triangle, the real part of its
  // diagonal and the conjugate of the entries below it above.
  complex_matrix qvr_lower_hermitian(array[,] complex a) {
    int n = size(a);
    complex_matrix[n, n] h;
    for (i in 1:n) {
      h[i, i] = to_complex(get_real(a[i, i]), 0);
      for (j in 1:(i - 1)) {
        h[i, j] = a[i, j];
        h[j, i] = conj(a[i, j]);
      }
    }
    return h;
  }
  vector qvr_hermitian_values(complex_matrix h) {
    return get_real(eigenvalues_sym(h));
  }
  array[] real qvr_eigvalsh(array[,] complex a) {
    return to_array_1d(qvr_hermitian_values(qvr_lower_hermitian(a)));
  }
  array[] real qvr_eigh_values(array[,] complex a) {
    return to_array_1d(qvr_hermitian_values(qvr_lower_hermitian(a)));
  }
  array[,] complex qvr_eigh_vectors(array[,] complex a) {
    return to_array_2d(eigenvectors_sym(qvr_lower_hermitian(a)));
  }
  // A function of a Hermitian positive-definite matrix applies it to the
  // eigenvalues in the eigenbasis.
  complex_matrix qvr_spectral(complex_matrix h, vector values) {
    complex_matrix[rows(h), cols(h)] basis = eigenvectors_sym(h);
    return diag_post_multiply(basis, values) * basis';
  }
  real qvr_logdet_pd(array[,] complex a) {
    return sum(log(qvr_hermitian_values(qvr_lower_hermitian(a))));
  }
  array[,] complex qvr_logm_spd(array[,] complex a) {
    complex_matrix[size(a), size(a)] h = qvr_lower_hermitian(a);
    return to_array_2d(qvr_spectral(h, log(qvr_hermitian_values(h))));
  }
  array[,] complex qvr_sqrtm_spd(array[,] complex a) {
    complex_matrix[size(a), size(a)] h = qvr_lower_hermitian(a);
    return to_array_2d(qvr_spectral(h, sqrt(qvr_hermitian_values(h))));
  }
  array[,] complex qvr_powm_spd(array[,] complex a, real p) {
    complex_matrix[size(a), size(a)] h = qvr_lower_hermitian(a);
    return to_array_2d(qvr_spectral(h, pow(qvr_hermitian_values(h), p)));
  }
  array[] real qvr_svdvals(array[,] complex a) {
    return to_array_1d(singular_values(to_matrix(a)));
  }
  // An orthonormal basis of the whole space whose leading columns are the
  // orthonormal columns of u: u, then the eigenvectors of the projection
  // onto u's orthogonal complement whose eigenvalue is one, which span
  // that complement.
  complex_matrix qvr_completed(complex_matrix u) {
    int m = rows(u);
    int k = cols(u);
    if (k == m) {
      return u;
    }
    complex_matrix[m, m] projection = -u * u';
    for (i in 1:m) {
      projection[i, i] += 1;
    }
    return append_col(u, eigenvectors_sym(projection)[:, (k + 1):m]);
  }
  array[,] complex qvr_svd_u(array[,] complex a, int full) {
    complex_matrix[size(a), min(size(a), size(a[1]))] u = svd_U(to_matrix(a));
    if (full) {
      return to_array_2d(qvr_completed(u));
    }
    return to_array_2d(u);
  }
  array[] real qvr_svd_s(array[,] complex a, int full) {
    return to_array_1d(singular_values(to_matrix(a)));
  }
  array[,] complex qvr_svd_v(array[,] complex a, int full) {
    complex_matrix[size(a[1]), min(size(a), size(a[1]))] v = svd_V(to_matrix(a));
    if (full) {
      return to_array_2d(qvr_completed(v));
    }
    return to_array_2d(v);
  }
  complex_matrix qvr_pseudo_inverse(complex_matrix a, real rtol) {
    vector[min(rows(a), cols(a))] s = singular_values(a);
    vector[num_elements(s)] kept = rep_vector(0, num_elements(s));
    for (k in 1:num_elements(s)) {
      if (s[k] > rtol * s[1]) {
        kept[k] = 1 / s[k];
      }
    }
    return diag_post_multiply(svd_V(a), kept) * svd_U(a)';
  }
  array[,] complex qvr_pinv(array[,] complex a, real rtol, int hermitian) {
    if (hermitian) {
      return to_array_2d(qvr_pseudo_inverse(qvr_lower_hermitian(a), rtol));
    }
    return to_array_2d(qvr_pseudo_inverse(to_matrix(a), rtol));
  }
  array[] complex qvr_lstsq(array[,] complex a, array[] complex b, real rtol) {
    return to_array_1d(qvr_pseudo_inverse(to_matrix(a), rtol) * to_vector(b));
  }
  array[,] complex qvr_lstsq(array[,] complex a, array[,] complex b, real rtol) {
    return to_array_2d(qvr_pseudo_inverse(to_matrix(a), rtol) * to_matrix(b));
  }
  int qvr_matrix_rank(array[,] complex a, real rtol) {
    vector[min(size(a), size(a[1]))] s = singular_values(to_matrix(a));
    int rank = 0;
    for (k in 1:num_elements(s)) {
      if (s[k] > rtol * s[1]) {
        rank += 1;
      }
    }
    return rank;
  }
  real qvr_vector_norm(array[] complex v, real p) {
    return qvr_vector_norm(to_array_1d(abs(to_vector(v))), p);
  }
  real qvr_matrix_norm(array[,] complex a, int order) {
    complex_matrix[size(a), size(a[1])] m = to_matrix(a);
    if (order == 2 || order == 5 || order == 6) {
      vector[min(rows(m), cols(m))] s = singular_values(m);
      if (order == 2) {
        return sum(s);
      }
      return order == 5 ? s[1] : s[num_elements(s)];
    }
    return qvr_norm_of(abs(m), order);
  }

  // The partial complex operations, rejected where the reference
  // machine refuses them.
  complex qvr_div_complex(complex a, complex b) {
    if (b == to_complex(0, 0)) reject("div_complex divides by zero");
    return a / b;
  }
  complex qvr_pow_complex(complex base, complex exponent) {
    if (base == to_complex(0, 0)) {
      if (exponent == to_complex(0, 0)) return to_complex(1, 0);
      if (get_real(exponent) > 0) return to_complex(0, 0);
      reject("pow_complex raises zero to an exponent whose real part is not positive");
    }
    return pow(base, exponent);
  }
  complex qvr_polar(real modulus, real angle) {
    if (modulus < 0) reject("polar takes a nonnegative modulus");
    return to_complex(modulus * cos(angle), modulus * sin(angle));
  }
  array[] complex qvr_polar(array[] real modulus, array[] real angle) {
    array[size(modulus)] complex out;
    for (k in 1:size(modulus)) {
      out[k] = qvr_polar(modulus[k], angle[k]);
    }
    return out;
  }

  // Discrete Fourier transforms of one signal. ``n`` is the transform
  // length, the signal zero-padded or cut to it, and ``norm`` is 0, 1 or 2
  // for the backward, ortho or forward normalization.
  complex_vector qvr_fit_length(array[] complex x, int n) {
    complex_vector[n] out;
    for (k in 1:n) {
      out[k] = k <= size(x) ? x[k] : to_complex(0, 0);
    }
    return out;
  }
  complex_vector qvr_fit_length(array[] real x, int n) {
    complex_vector[n] out;
    for (k in 1:n) {
      out[k] = to_complex(k <= size(x) ? x[k] : 0, 0);
    }
    return out;
  }
  real qvr_dft_scale(int n, int norm, int inverse) {
    if (norm == 1) return inv_sqrt(n);
    if ((norm == 0) == (inverse == 1)) return inv(n);
    return 1;
  }
  array[] complex qvr_complex_array(complex_vector v) {
    array[num_elements(v)] complex out;
    for (k in 1:num_elements(v)) {
      out[k] = v[k];
    }
    return out;
  }
  array[] complex qvr_dft(array[] complex x, int n, int norm) {
    return qvr_complex_array(fft(qvr_fit_length(x, n)) * qvr_dft_scale(n, norm, 0));
  }
  array[] complex qvr_dft(array[] real x, int n, int norm) {
    return qvr_complex_array(fft(qvr_fit_length(x, n)) * qvr_dft_scale(n, norm, 0));
  }
  array[] complex qvr_idft(array[] complex x, int n, int norm) {
    return qvr_complex_array(inv_fft(qvr_fit_length(x, n)) * (n * qvr_dft_scale(n, norm, 1)));
  }
  array[] complex qvr_idft(array[] real x, int n, int norm) {
    return qvr_complex_array(inv_fft(qvr_fit_length(x, n)) * (n * qvr_dft_scale(n, norm, 1)));
  }
  array[] complex qvr_rdft(array[] real x, int n, int norm) {
    array[n] complex full = qvr_dft(x, n, norm);
    return full[1:(n %/% 2 + 1)];
  }
  array[] real qvr_irdft(array[] complex x, int n, int norm) {
    // The Hermitian extension of the half spectrum; the real part of its
    // inverse reads the zero and Nyquist bins' real parts, as irfft does.
    complex_vector[n] full;
    for (k in 1:n) {
      full[k] = k <= n %/% 2 + 1 ? x[k] : conj(x[n - k + 2]);
    }
    complex_vector[n] inverse = inv_fft(full) * (n * qvr_dft_scale(n, norm, 1));
    array[n] real out;
    for (k in 1:n) {
      out[k] = get_real(inverse[k]);
    }
    return out;
  }
  array[] real qvr_dft_frequencies(int n, real spacing) {
    array[n] real out;
    for (k in 1:n) {
      out[k] = (k - 1 < (n + 1) %/% 2 ? k - 1 : k - 1 - n) / (n * spacing);
    }
    return out;
  }
  array[] real qvr_rdft_frequencies(int n, real spacing) {
    array[n %/% 2 + 1] real out;
    for (k in 1:(n %/% 2 + 1)) {
      out[k] = (k - 1) / (n * spacing);
    }
    return out;
  }
  // The input locations of a Gaussian process in the form
  // gp_exp_quad_cov reads: one real per location, or one vector of
  // features per location.
  array[] real qvr_gp_locations(vector x) {
    return to_array_1d(x);
  }
  array[] real qvr_gp_locations(array[] real x) {
    return x;
  }
  array[] vector qvr_gp_locations(matrix x) {
    array[rows(x)] vector[cols(x)] out;
    for (i in 1:rows(x)) {
      out[i] = x[i]';
    }
    return out;
  }
  array[] vector qvr_gp_locations(array[,] real x) {
    array[size(x)] vector[size(x) == 0 ? 0 : size(x[1])] out;
    for (i in 1:size(x)) {
      out[i] = to_vector(x[i]);
    }
    return out;
  }
}
