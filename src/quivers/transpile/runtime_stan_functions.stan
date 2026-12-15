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
  matrix qvr_lower_symmetric(array[,] real a) {
    return symmetrize_from_lower_tri(to_matrix(a));
  }
  array[,] real qvr_transpose(array[,] real a) {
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
  array[] real qvr_svdvals(array[,] real a) {
    return to_array_1d(singular_values(to_matrix(a)));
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
}
