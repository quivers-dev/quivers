"""Runtime distributions included in emitted PyMC programs.

`ContinuousBernoulli` defines the normalized continuous-Bernoulli log density
through `pymc.CustomDist`. `LKJCholesky` supplies a density and sampler for
correlation Cholesky factors without the standard-deviation prior carried by
`pymc.LKJCholeskyCov`.

The renderer parses these definitions with its Python grammar and copies their
function-definition subtrees into emitted source.
"""

from __future__ import annotations

import numpy as np
import pymc
import pytensor.tensor as pt


def _continuous_bernoulli_logp(value, lam):
    """Log-density of the continuous-Bernoulli distribution with
    probability parameter ``lam`` on the unit interval.

    The density is ``C(lam) * lam**x * (1 - lam)**(1 - x)`` with
    normaliser ``C(lam) = 2 * arctanh(1 - 2 * lam) / (1 - 2 * lam)``,
    which has a removable singularity at ``lam == 0.5`` where the
    constant equals ``2``. The log-density is negative infinity off the
    unit interval."""
    z = 1.0 - 2.0 * lam
    log_norm = pt.switch(
        pt.lt(pt.abs(z), 1e-6),
        pt.log(2.0),
        pt.log(2.0 * pt.arctanh(z) / z),
    )
    inside = pt.ge(value, 0.0) & pt.le(value, 1.0)
    log_density = value * pt.log(lam) + (1.0 - value) * pt.log(1.0 - lam) + log_norm
    return pt.switch(inside, log_density, -np.inf)


def _continuous_bernoulli_random(lam, rng=None, size=None):
    """Inverse-CDF sampler for the continuous-Bernoulli distribution.

    With ``a = log(lam / (1 - lam))`` the CDF inverts to
    ``x = log(1 + (2 * lam - 1) * u / (1 - lam)) / a`` for a uniform
    draw ``u``; at ``lam == 0.5`` the distribution is uniform on the
    unit interval, so ``x == u``."""
    lam = np.asarray(lam, dtype="float64")
    draw_size = size if size is not None else lam.shape
    u = rng.uniform(size=draw_size)
    near_half = np.abs(2.0 * lam - 1.0) < 1e-6
    safe_lam = np.where(near_half, 0.25, lam)
    a = np.log(safe_lam / (1.0 - safe_lam))
    shifted = np.log(1.0 + (2.0 * safe_lam - 1.0) * u / (1.0 - safe_lam)) / a
    return np.where(near_half, u, shifted)


def _bernoulli_logit_logp(value, logit_p):
    """Log mass of a Bernoulli outcome ``value`` given by its log-odds.

    ``value * l - softplus(l)``: PyTensor's ``softplus`` is the stable
    ``log(1 + exp(l))``, so the mass keeps its digits where the
    probability is within an ulp of zero or one, as reading the log of
    the probability's complement would not. A value other than zero and
    one has no mass."""
    outcome = pt.eq(value, 0) | pt.eq(value, 1)
    return pt.switch(outcome, value * logit_p - pt.softplus(logit_p), -np.inf)


def _bernoulli_logit_random(logit_p, rng, size=None):
    """Draw a Bernoulli outcome at log-odds ``logit_p``."""
    logit_p = np.asarray(logit_p, dtype="float64")
    draw_size = size if size is not None else logit_p.shape
    u = rng.uniform(size=draw_size)
    return (u < 1.0 / (1.0 + np.exp(-logit_p))).astype("int64")


def BernoulliLogit(name, logit_p, **kwargs):
    """Bernoulli random variable given by its log-odds, for PyMC.

    Wraps [`pymc.CustomDist`][pymc.CustomDist] with the mass written
    from the log-odds, under the call shape of
    ``pymc.Bernoulli(name, logit_p=...)``."""
    return pymc.CustomDist(
        name,
        logit_p,
        logp=_bernoulli_logit_logp,
        random=_bernoulli_logit_random,
        dtype="int64",
        **kwargs,
    )


def ContinuousBernoulli(name, probs, **kwargs):
    """Continuous-Bernoulli random variable for PyMC.

    Wraps [`pymc.CustomDist`][pymc.CustomDist] with the exact
    continuous-Bernoulli log-density, so the family is available under
    the same call shape as a built-in ``pymc.<Family>(name, ...)``
    constructor."""
    return pymc.CustomDist(
        name,
        probs,
        logp=_continuous_bernoulli_logp,
        random=_continuous_bernoulli_random,
        dtype="float64",
        **kwargs,
    )


def _lkj_cholesky_log_normalizer(n, eta):
    """Log normalising constant of the LKJ density over correlation
    Cholesky factors of an ``n`` by ``n`` correlation matrix.

    With ``d = n - 1`` and ``alpha = eta + d / 2`` the constant is
    ``d * log(pi) / 2 + mvlgamma(alpha - 1/2, d) - d * lgamma(alpha)``,
    where the multivariate log-gamma is expanded as
    ``d (d - 1) / 4 * log(pi) + sum_j lgamma(alpha - 1/2 - j/2)`` over
    ``j`` in ``0 .. d - 1``."""
    dm1 = n - 1
    alpha = eta + 0.5 * dm1
    shifted = pt.shape_padright(alpha) - 0.5 - 0.5 * pt.arange(dm1, dtype="float64")
    numerator = 0.25 * dm1 * (dm1 - 1) * np.log(np.pi) + pt.sum(
        pt.gammaln(shifted), axis=-1
    )
    return 0.5 * dm1 * np.log(np.pi) + numerator - dm1 * pt.gammaln(alpha)


def _lkj_cholesky_logp(value, n, eta):
    """Log-density of the LKJ distribution over the lower-triangular
    Cholesky factor ``value`` of an ``n`` by ``n`` correlation matrix
    with concentration ``eta``.

    The correlation matrix ``M = value @ value.T`` has LKJ density
    proportional to ``det(M) ** (eta - 1)``, and the Jacobian of the
    factorisation contributes ``prod_i value[i, i] ** (n - i)``, so the
    density of the factor is proportional to
    ``prod_i value[i, i] ** (2 * eta - 2 + n - i)`` for one-based
    ``i``. It is zero at a matrix that is no such factor: one with an
    entry above the diagonal, a diagonal entry that is not positive, or
    a row that is not of unit length within the rounding of single
    precision."""
    diagonal = pt.as_tensor(pt.diagonal(value, axis1=-2, axis2=-1))
    norms = pt.sum(pt.square(value), axis=-1)
    factor = (
        pt.all(pt.eq(pt.triu(value, k=1), 0.0), axis=(-2, -1))
        & pt.all(pt.gt(diagonal, 0.0), axis=-1)
        & pt.all(pt.le(pt.abs(norms - 1.0), 1.2e-6 * n), axis=-1)
    )
    order = 2.0 * (eta - 1.0) + n - pt.arange(2, n + 1, dtype="float64")
    unnormalized = pt.sum(order * pt.log(diagonal[..., 1:]), axis=-1)
    log_density = unnormalized - _lkj_cholesky_log_normalizer(n, eta)
    return pt.switch(factor, log_density, -np.inf)


def _lkj_cholesky_draw(n, eta, rng, size=None):
    """Draw the lower-triangular Cholesky factor of a correlation
    matrix distributed as LKJ with concentration ``eta`` on an ``n`` by
    ``n`` correlation matrix, by the C-vine method of Lewandowski,
    Kurowicka, and Joe.

    The canonical partial correlations are mutually independent: the
    partial correlation between variables ``i`` and ``j`` given
    ``0 .. j - 1`` (zero-based, ``j < i``) is ``2 * B - 1`` for ``B``
    drawn from ``Beta(b_j, b_j)`` with ``b_j = eta + (n - 2 - j) / 2``.
    The partial-correlation recursion
    ``L[i, j] = z[i, j] * prod_{k < j} sqrt(1 - z[i, k] ** 2)`` with
    ``L[i, i] = prod_{k < i} sqrt(1 - z[i, k] ** 2)`` maps those
    partial correlations straight to the Cholesky factor ``L`` of the
    correlation matrix ``L @ L.T``, so ``L`` follows the same LKJ law
    over factors that [`_lkj_cholesky_logp`][quivers.transpile.runtime_pymc._lkj_cholesky_logp]
    scores. Its off-diagonal correlation marginals match the LKJ law
    and stay exchangeable across off-diagonals.

    ``rng`` is the generator PyMC threads through the random callback
    and ``size`` is the requested batch shape. The result has shape
    ``batch + (n, n)`` where ``batch`` is ``size`` when given, else the
    shape of ``eta``."""
    eta = np.asarray(eta, dtype="float64")
    if size is None:
        batch = eta.shape
    else:
        batch = tuple(int(s) for s in np.atleast_1d(size))
    eta_b = np.broadcast_to(eta, batch)
    factor = np.zeros((*batch, n, n), dtype="float64")
    factor[..., 0, 0] = 1.0
    for i in range(1, n):
        acc = np.ones(batch, dtype="float64")
        for j in range(i):
            beta = eta_b + 0.5 * (n - 2 - j)
            partial = 2.0 * rng.beta(beta, beta) - 1.0
            factor[..., i, j] = partial * acc
            acc = acc * np.sqrt(1.0 - partial * partial)
        factor[..., i, i] = acc
    return factor


def LKJCholesky(name, n, eta, **kwargs):
    """LKJ random variable over correlation Cholesky factors for PyMC.

    The value is the ``n`` by ``n`` lower-triangular Cholesky factor of
    a correlation matrix, carried in unconstrained coordinates by
    [`CholeskyCorrTransform`][pymc.distributions.transforms.CholeskyCorrTransform].
    Draws come from the C-vine sampler
    [`_lkj_cholesky_draw`][quivers.transpile.runtime_pymc._lkj_cholesky_draw],
    which returns the Cholesky factor directly, and the log-density is
    the normalised density of the factor, so both the forward samples
    and the total log-density match the QVR model's
    `torch.distributions.LKJCholesky` term.

    A length-``n`` zero vector rides along as a second distribution
    parameter: it carries the correlation dimension ``n`` into PyMC's
    core-shape inference for the multivariate random callback, which
    cannot read ``n`` off the scalar ``eta`` alone. The sampler and the
    log-density both ignore its value."""
    n = int(n)
    dim_marker = np.zeros(n, dtype="float64")

    def random(eta, dim_marker, rng=None, size=None):
        return _lkj_cholesky_draw(n, eta, rng, size)

    def logp(value, eta, dim_marker):
        return _lkj_cholesky_logp(value, n, eta)

    return pymc.CustomDist(
        name,
        eta,
        dim_marker,
        random=random,
        logp=logp,
        signature="(),(n)->(n,n)",
        default_transform=pymc.distributions.transforms.CholeskyCorrTransform(
            n=n, upper=False
        ),
        **kwargs,
    )


# qvr-shared-probability:pymc:start
# qvr-shared-probability:pymc:end


def _qvr_bool_not(value):
    if isinstance(value, bool):
        return not value
    return pymc.pytensorf.pt.invert(value)


def _qvr_index_fold(extent, state, step, collect):
    # A pure step at every index as one `pytensor.scan`: `step(state)(index)`
    # is the next state; the states after every step stacked, or the last.
    # The carried state takes the dtype one step gives it, and the model's
    # random variables enter as non-sequences, so the step reads their
    # values rather than drawing them again inside the loop.
    pt = pymc.pytensorf.pt
    initial = pt.as_tensor(state)
    initial = pt.cast(initial, pt.as_tensor(step(initial)(0)).dtype)
    states = pymc.pytensorf.pytensor.scan(
        fn=lambda index, current, *captured: step(current)(index),
        sequences=[pt.arange(extent)],
        outputs_info=[initial],
        non_sequences=list(pymc.modelcontext(None).basic_RVs),
        return_updates=False,
    )
    return states if collect else states[-1]


# The dense linear-algebra builtins PyTensor computes by composition. Each
# reads its operands as tensors, so data arrays and model variables both
# serve, and each keeps the leading batch axes. A self-adjoint operand is
# read from its lower triangle, as the builtin reads it.


def _qvr_linalg_transposed(a):
    return pymc.pytensorf.pt.swapaxes(a, -1, -2)


def _qvr_linalg_lower_symmetric(a):
    pt = pymc.pytensorf.pt
    a = pt.as_tensor(a)
    lower = pt.tril(a)
    return lower + _qvr_linalg_transposed(pt.tril(a, -1))


def _qvr_linalg_vector_rhs(a, b):
    # A right-hand side is a tensor of vectors when it has one axis or the
    # axes of the matrices without their last, as far as shapes are known.
    if b.ndim == 1:
        return True
    if b.ndim != a.ndim - 1:
        return False
    return all(
        left is None or right is None or left == right
        for left, right in zip(b.type.shape, a.type.shape[:-1])
    )


def _qvr_linalg_adjoint(a):
    pt = pymc.pytensorf.pt
    return pt.conj(_qvr_linalg_transposed(pt.as_tensor(a)))


def _qvr_linalg_outer(u, v):
    pt = pymc.pytensorf.pt
    return pt.as_tensor(u)[..., :, None] * pt.as_tensor(v)[..., None, :]


def _qvr_linalg_logdet_pd(a):
    pt = pymc.pytensorf.pt
    factor = pt.linalg.cholesky(pt.as_tensor(a))
    return 2.0 * pt.sum(pt.log(pt.diagonal(factor, axis1=-2, axis2=-1)), axis=-1)


def _qvr_linalg_cholesky_solve(factor, b, lower=True):
    pt = pymc.pytensorf.pt
    factor, b = pt.as_tensor(factor), pt.as_tensor(b)
    vector = _qvr_linalg_vector_rhs(factor, b)
    return pt.linalg.cho_solve((factor, lower), b, b_ndim=1 if vector else 2)


def _qvr_linalg_svd(a, full=False):
    # The factors u, s and v with a = u diag(s) v^*, where PyTensor returns
    # v^*.
    pt = pymc.pytensorf.pt
    u, s, vh = pt.linalg.svd(pt.as_tensor(a), full_matrices=full, compute_uv=True)
    return u, s, pt.conj(_qvr_linalg_transposed(vh))


def _qvr_linalg_kept(s, rtol):
    # The singular values above rtol times the largest.
    pt = pymc.pytensorf.pt
    return pt.gt(s, pt.as_tensor(rtol)[..., None] * pt.max(s, axis=-1, keepdims=True))


def _qvr_linalg_pinv(a, rtol, hermitian=False):
    pt = pymc.pytensorf.pt
    a = _qvr_linalg_lower_symmetric(a) if hermitian else pt.as_tensor(a)
    u, s, vh = pt.linalg.svd(a, full_matrices=False, compute_uv=True)
    inverse = pt.switch(_qvr_linalg_kept(s, rtol), 1.0 / s, 0.0)
    return (
        pt.conj(_qvr_linalg_transposed(vh))
        * inverse[..., None, :]
        @ pt.conj(_qvr_linalg_transposed(u))
    )


def _qvr_linalg_lstsq(a, b, rtol):
    pt = pymc.pytensorf.pt
    a, b = pt.as_tensor(a), pt.as_tensor(b)
    pseudo_inverse = _qvr_linalg_pinv(a, rtol)
    if _qvr_linalg_vector_rhs(a, b):
        return pt.sum(pseudo_inverse * b[..., None, :], axis=-1)
    return pseudo_inverse @ b


def _qvr_linalg_matrix_rank(a, rtol):
    pt = pymc.pytensorf.pt
    s = pt.linalg.svd(pt.as_tensor(a), full_matrices=False, compute_uv=False)
    return pt.sum(_qvr_linalg_kept(s, rtol), axis=-1)


def _qvr_linalg_spectral(a, function):
    # A function of a symmetric positive-definite matrix applies it to the
    # eigenvalues in the eigenbasis.
    pt = pymc.pytensorf.pt
    values, basis = pt.linalg.eigh(pt.as_tensor(a))
    return basis * function(values)[..., None, :] @ _qvr_linalg_transposed(basis)


def _qvr_linalg_logm_spd(a):
    return _qvr_linalg_spectral(a, pymc.pytensorf.pt.log)


def _qvr_linalg_sqrtm_spd(a):
    return _qvr_linalg_spectral(a, pymc.pytensorf.pt.sqrt)


def _qvr_linalg_powm_spd(a, p):
    pt = pymc.pytensorf.pt
    return _qvr_linalg_spectral(a, lambda values: values ** pt.as_tensor(p)[..., None])


def _qvr_linalg_vector_norm(v, ord="2"):
    # The norm of the order the string names: the largest or smallest
    # magnitude for an infinite order, the count of nonzero entries for
    # order zero, and (sum |v|^p)^(1/p) otherwise.
    pt = pymc.pytensorf.pt
    magnitude = pt.abs(pt.as_tensor(v))
    order = float(ord)
    if order == float("inf"):
        return pt.max(magnitude, axis=-1)
    if order == float("-inf"):
        return pt.min(magnitude, axis=-1)
    if order == 0.0:
        return pt.sum(pt.neq(magnitude, 0.0), axis=-1).astype("float64")
    return pt.sum(magnitude**order, axis=-1) ** (1.0 / order)


def _qvr_linalg_matrix_norm(a, ord="fro"):
    # The Frobenius and nuclear norms, the largest and smallest column sum
    # of magnitudes (1, -1), singular value (2, -2), and row sum of
    # magnitudes (inf, -inf).
    pt = pymc.pytensorf.pt
    a = pt.as_tensor(a)
    if ord == "fro":
        return pt.sqrt(pt.sum(pt.abs(a) ** 2, axis=(-2, -1)))
    if ord in ("nuc", "2", "-2"):
        s = pt.linalg.svd(a, full_matrices=False, compute_uv=False)
        if ord == "nuc":
            return pt.sum(s, axis=-1)
        return pt.max(s, axis=-1) if ord == "2" else pt.min(s, axis=-1)
    axis = -2 if ord in ("1", "-1") else -1
    sums = pt.sum(pt.abs(a), axis=axis)
    return pt.max(sums, axis=-1) if ord in ("1", "inf") else pt.min(sums, axis=-1)


def _qvr_linalg_cond(a, ord="2"):
    # The ratio of extreme singular values for the orders 2 and -2, and
    # otherwise the norm of the matrix times the norm of its inverse.
    pt = pymc.pytensorf.pt
    a = pt.as_tensor(a)
    if ord in ("2", "-2"):
        s = pt.linalg.svd(a, full_matrices=False, compute_uv=False)
        ratio = pt.max(s, axis=-1) / pt.min(s, axis=-1)
        return ratio if ord == "2" else 1.0 / ratio
    return _qvr_linalg_matrix_norm(a, ord) * _qvr_linalg_matrix_norm(
        pt.linalg.inv(a), ord
    )
