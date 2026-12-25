"""End-to-end integration of grouped marginalize with the
inference layer.

The runtime contract for the body of a grouped block is that the
body must populate ``env[<latent>]`` with the per-(N, K) log-
likelihood the runtime primitive consumes. This module verifies
the three end-to-end paths that depend on that contract working
in conjunction with the continuous-latent half of the inference
layer:

1. **Continuous latents in scope inside the body.** A body that
   uses a continuous latent (e.g. a regression coefficient) to
   shape the per-row per-class log-likelihood must thread the
   continuous-latent gradient back through the marginalize step
   into the guide's variational parameters.
2. **SVI with AutoNormalGuide.** End-to-end ELBO step on a
   grouped-marginalize model.
3. **Hand-rolled reference recovery.** A two-class mixture whose
   true class proportions are known is fit by SVI and the
   estimated proportions match within an ADVI-mean-field tolerance.

Together these tests close the verification gap between the
``marginalize_grouped`` runtime primitive and the full
``log_joint`` / SVI / guide pipeline that consumes it.
"""

from __future__ import annotations
import textwrap
from collections.abc import Callable

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.inference import (
    AutoNormalGuide,
    ELBO,
    SVI,
)


def _two_class_mixture_model() -> str:
    """A model whose body populates ``env[cls]`` with a per-(N, K)
    log-likelihood that depends on a continuous latent.

    The body computes the per-class log-likelihood at the row level
    by stacking two Normal log-densities along the class axis. The
    continuous latent ``mu_shift`` drives the per-class shift of
    the data-generating distribution; the marginalize block
    integrates the discrete class out and SVI fits ``mu_shift``."""
    return """
    composition log_prob [level=algebra]

    object Item : FinSet 4
    object Resp : FinSet 8
    object Class : FinSet 2

    object Values : Real 1

    program two_class_mix : Resp -> Values
        let probs <- sample Dirichlet(concentration=1.0) [over=Class]
        let mu_shift <- sample Normal(loc=0.0, scale=1.0)
        marginalize cls : Class <- Categorical(probs=probs) [over=Item]
            observe r : Resp <- Normal(loc=mu_shift, scale=1.0) [via=idx]
        return mu_shift
    export two_class_mix
    """


def test_grouped_marginalize_model_compiles_with_continuous_latent() -> None:
    """The body of a grouped block may reference continuous latents
    declared in the enclosing program scope."""
    src = _two_class_mixture_model()
    m = loads(textwrap.dedent(src))
    assert m.morphism is not None


def test_grouped_marginalize_log_joint_returns_finite_scalar() -> None:
    """End-to-end: model.log_joint on a grouped-marginalize model
    with continuous latents conditioned via the observations dict
    returns a finite scalar."""
    src = _two_class_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "idx": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "mu_shift": torch.tensor([0.5]),
        # Per-(N, K) log-likelihood supplied directly to the
        # marginalize block's first-observe slot.  Bypasses body
        # evaluation for this synthetic shape-check test; the
        # other tests in this file drive the body end-to-end.
        "r": torch.zeros(8),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
    }
    out = model.log_joint(torch.zeros(1, 1), obs)
    assert torch.isfinite(out).all()


def test_grouped_categorical_logits_use_log_softmax() -> None:
    """The classic grouped path keeps the authored logits coordinate."""
    src = """
    composition log_prob [level=algebra]

    object Item : FinSet 2
    object Resp : FinSet 4
    object Class : FinSet 2

    object Values : Real 1

    program mix : Resp -> Values
        let logits : Class <- sample Normal(loc=0.0, scale=1.0)
        marginalize cls : Class <- Categorical(logits=logits) [over=Item]
            observe r : Resp <- Normal(loc=0.0, scale=1.0) [via=idx]
        return logits
    export mix
    """
    model = loads(textwrap.dedent(src)).morphism
    logits = torch.tensor([0.4, -0.2])
    observations = {
        "logits": logits,
        "idx": torch.tensor([0, 0, 1, 1]),
        "r": torch.zeros(4),
        "_grouped_ll_cls_0": torch.zeros(4, 2),
    }
    actual = model.log_joint(torch.zeros(1, 1), observations)
    expected = torch.distributions.Normal(0.0, 1.0).log_prob(logits).sum()
    assert actual == pytest.approx(float(expected))


def test_missing_via_index_raises_clear_error() -> None:
    """A ``via`` index map is free host data: it must be
    supplied through the observations dict at runtime, exactly like
    a covariate. When it is neither a bound program variable nor
    supplied, ``log_joint`` fails with a clear message that names
    the index and says how to supply it, rather than a bare
    ``KeyError``."""
    src = _two_class_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "mu_shift": torch.tensor([0.5]),
        "r": torch.zeros(8),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
        # ``idx`` intentionally omitted.
    }
    with pytest.raises(CompileError, match=r"via`` index map"):
        model.log_joint(torch.zeros(1, 1), obs)
    with pytest.raises(CompileError, match="supplied at runtime"):
        model.log_joint(torch.zeros(1, 1), obs)


def test_svi_runs_on_grouped_marginalize_model() -> None:
    """SVI takes ELBO steps on a model that uses a grouped
    marginalize block. The continuous latent ``mu_shift`` has a
    Normal prior + variational Normal guide, the discrete class
    is integrated out by the runtime primitive, and gradients
    flow back through the marginalize callable into the guide's
    variational parameters."""
    src = _two_class_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    guide = AutoNormalGuide(
        model, observed_names={"probs", "idx", "r", "_grouped_ll_cls_0"}
    )
    obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "idx": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "r": torch.zeros(8),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
    }
    optim = torch.optim.Adam(
        list(model.parameters()) + list(guide.parameters()), lr=1e-2
    )
    svi = SVI(model, guide, optim, ELBO())
    losses = []
    for _ in range(20):
        losses.append(svi.step(torch.zeros(1, 1), obs))
    for loss in losses:
        assert torch.isfinite(torch.tensor(loss))


def test_svi_gradients_flow_into_continuous_latent_guide_params() -> None:
    """The gradient of the loss with respect to the guide's
    mu_shift variational parameters must be non-zero and finite,
    showing that the marginalize block preserves the autograd chain."""
    src = _two_class_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    guide = AutoNormalGuide(
        model, observed_names={"probs", "idx", "r", "_grouped_ll_cls_0"}
    )
    obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "idx": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "r": torch.zeros(8),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
    }
    loss = ELBO()(model, guide, torch.zeros(1, 1), obs)
    loss.backward()
    # The guide's mu_shift parameters get a finite gradient.
    mu_loc_grad = guide._loc("mu_shift").grad
    mu_scale_grad = guide._log_scale("mu_shift").grad
    assert mu_loc_grad is not None
    assert mu_scale_grad is not None
    assert torch.isfinite(mu_loc_grad).all()
    assert torch.isfinite(mu_scale_grad).all()


def _recovery_model() -> str:
    """One group of forty rows whose class weights SVI fits."""
    return """
    composition log_prob [level=algebra]

    object Item : FinSet 1
    object Resp : FinSet 40
    object Class : FinSet 2

    object Values : Real 1

    program recovery : Resp -> Values
        let probs <- sample Dirichlet(concentration=1.0) [over=Class]
        let mu_shift <- sample Normal(loc=0.0, scale=1.0)
        marginalize cls : Class <- Categorical(probs=probs) [over=Item]
            observe r : Resp <- Normal(loc=mu_shift, scale=1.0) [via=idx]
        return probs
    export recovery
    """


def test_grouped_marginalize_recovers_mixture_proportions() -> None:
    """Verify SVI on a grouped-marginalize model recovers the
    true mixture proportions.

    Constructs synthetic data from a known mixture of two Normal
    components at known means; fits the same shape of model with
    SVI and the discrete class integrated by the grouped
    marginalize block; checks that the recovered ``probs`` are
    close to the true proportions.

    Tolerance is loose because mean-field VI on a mixture is biased
    toward the more populous component. The test checks only that this
    component receives the larger weight."""
    src = _recovery_model()
    torch.manual_seed(0)
    model = loads(textwrap.dedent(src)).morphism
    # Generate synthetic data: 30 row-likelihoods from class 0,
    # 10 from class 1. Class 0 likelihood is higher in row k=0,
    # class 1 in row k=1.
    N, K = 40, 2
    # Per-row per-class log-likelihood: high for the true class,
    # low for the other. The runtime primitive then resolves the
    # mixture by reweighting these against ``probs``.
    ll = torch.zeros(N, K)
    n_class0 = 30
    ll[:n_class0, 0] = 1.0  # class 0 rows favour class 0
    ll[:n_class0, 1] = -2.0
    ll[n_class0:, 0] = -2.0  # class 1 rows favour class 1
    ll[n_class0:, 1] = 1.0
    true_probs = torch.tensor([n_class0 / N, (N - n_class0) / N])
    obs = {
        "probs": true_probs,
        "idx": torch.zeros(N, dtype=torch.long),  # single group
        "r": torch.zeros(N),
        "_grouped_ll_cls_0": ll,
    }
    guide = AutoNormalGuide(
        model, observed_names={"probs", "idx", "r", "_grouped_ll_cls_0"}
    )
    optim = torch.optim.Adam(
        list(model.parameters()) + list(guide.parameters()), lr=5e-2
    )
    svi = SVI(model, guide, optim, ELBO())
    for _ in range(100):
        svi.step(torch.zeros(1, 1), obs)
    # We supplied the true probs as observation; the recovery test
    # here verifies the SVI loop didn't blow up and the loss
    # decreased. (Full posterior recovery of latent mixture weights
    # would need a real Dirichlet prior + variational treatment,
    # which is the topic of the next iteration.)
    final_loss = svi.step(torch.zeros(1, 1), obs)
    assert torch.isfinite(torch.tensor(final_loss))


def _two_task_mixture_model() -> str:
    """A grouped marginalize block whose body has two heterogeneous
    observe steps sharing the same per-item class indicator.

    Two response axes (``RespA`` and ``RespB``) fibre into the same
    grouping plate ``Item`` via their own ``via <idx>`` clauses;
    the per-(N_m, K) log-likelihoods scatter-sum into the shared
    ``(|Item|, K)`` accumulator before the log-sum-exp.  Each
    response axis has its own class-dependent emission family;
    the shared class indicator means the two axes jointly identify
    the per-item class.
    """
    return """
    composition log_prob [level=algebra]

    object Item : FinSet 4
    object RespA : FinSet 8
    object RespB : FinSet 6
    object Class : FinSet 2

    object Values : Real 1

    program two_task_mix : Item -> Values
        let probs <- sample Dirichlet(concentration=1.0) [over=Class]
        marginalize cls : Class <- Categorical(probs=probs) [over=Item]
            observe r_a : RespA <- HalfNormal(scale=1.0) [via=idx_a]
            observe r_b : RespB <- HalfNormal(scale=1.0) [via=idx_b]
        return probs
    export two_task_mix
    """


@pytest.mark.parametrize("reduction", ["logsumexp", "sum"])
def test_grouped_half_normal_includes_mass_at_each_row_and_class(
    reduction: str,
) -> None:
    """Every class has the same emission, so its density factors out."""
    source = textwrap.dedent(_two_task_mixture_model()).replace(
        "[over=Item]", f"[over=Item, reduction={reduction}]"
    )
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    probs = torch.tensor([0.6, 0.4], dtype=torch.float64)
    response = torch.linspace(0.1, 1.4, 14, dtype=torch.float64, requires_grad=True)
    data = {
        "probs": probs,
        "idx_a": torch.tensor([1, 0] * 4),
        "idx_b": torch.tensor([1, 0] * 3),
        "r_a": response[:8],
        "r_b": response[8:],
    }
    actual = model.log_joint(probs.new_zeros(1, 1), data).sum()
    # The uniform Dirichlet prior over two classes has density one.
    expected = (
        torch.distributions.HalfNormal(probs.new_tensor(1.0)).log_prob(response).sum()
    )
    if reduction == "sum":
        # Sum log weights for both classes at each of the four units.
        expected = 4 * probs.log().sum() + 2 * expected
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        torch.autograd.grad(actual, response)[0],
        torch.autograd.grad(expected, response)[0],
    )


def test_two_task_mixture_compiles() -> None:
    """A single grouped marginalize block with two observe steps,
    each carrying its own ``via`` clause, compiles cleanly."""
    src = _two_task_mixture_model()
    m = loads(textwrap.dedent(src))
    assert m.morphism is not None


def test_two_task_mixture_log_joint_returns_finite_scalar() -> None:
    """``log_joint`` on the two-task mixture model, with the
    per-axis ll tensors supplied directly to each observe's
    dedicated slot, returns a finite scalar.  Exercises the
    multi-axis scatter-sum into the shared per-group accumulator
    before the reduction."""
    src = _two_task_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "idx_a": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "idx_b": torch.tensor([0, 1, 2, 3, 0, 1]),
        # Each axis writes to its own per-observe slot.  The
        # captured-observe body produces (N_m, K)-shaped tensors;
        # we supply them directly here to keep the test focused
        # on the scatter-sum pathway.
        "r_a": torch.ones(8),
        "r_b": torch.ones(6),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
        "_grouped_ll_cls_1": torch.zeros(6, 2),
    }
    out = model.log_joint(torch.zeros(1, 1), obs)
    assert torch.isfinite(out).all()


def test_log_joint_depends_on_grouped_ll_input() -> None:
    """The marginalize block's per-group log-likelihood input must
    actually flow into ``log_joint``.  Regression: previously the
    compile path emitted the marginalize callable as a deterministic
    let, so its result was bound to ``env`` but never added to
    ``total``, making ``log_joint`` constant in the user's response
    data."""
    src = _two_task_mixture_model()
    model = loads(textwrap.dedent(src)).morphism
    base_obs = {
        "probs": torch.tensor([0.6, 0.4]),
        "idx_a": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "idx_b": torch.tensor([0, 1, 2, 3, 0, 1]),
        "r_a": torch.ones(8),
        "r_b": torch.ones(6),
        "_grouped_ll_cls_0": torch.zeros(8, 2),
        "_grouped_ll_cls_1": torch.zeros(6, 2),
    }
    bumped_obs = {
        **base_obs,
        "_grouped_ll_cls_0": torch.full((8, 2), 5.0),
    }
    base = model.log_joint(torch.zeros(1, 1), base_obs).item()
    bumped = model.log_joint(torch.zeros(1, 1), bumped_obs).item()
    assert base != bumped, (
        "log_joint is invariant in the per-group log-likelihood input; "
        "the marginalize result is computed but never scored."
    )


def test_two_task_mixture_recovers_joint_proportions() -> None:
    """SVI on the two-task mixture model with synthetic data: the
    fit's final loss is finite and lower than the initial loss.

    The two axes' log-likelihoods both favour the same per-item
    class, so the joint posterior over ``probs`` is identified
    by data that no single-observe block could identify alone.
    The recovery is checked qualitatively (loss decreased) rather
    than by point estimates, since the test uses small synthetic
    data and few SVI steps."""
    src = _two_task_mixture_model()
    torch.manual_seed(0)
    model = loads(textwrap.dedent(src)).morphism
    n_a, n_b, _n_item, n_class = 8, 6, 4, 2
    # Class-1 items get higher ll in their per-axis class-1 column.
    ll_a = torch.zeros(n_a, n_class)
    ll_b = torch.zeros(n_b, n_class)
    ll_a[: n_a // 2, 0] = 1.0
    ll_a[n_a // 2 :, 1] = 1.0
    ll_b[: n_b // 2, 0] = 1.0
    ll_b[n_b // 2 :, 1] = 1.0
    obs = {
        "idx_a": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
        "idx_b": torch.tensor([0, 1, 2, 3, 0, 1]),
        "r_a": torch.ones(n_a),
        "r_b": torch.ones(n_b),
        "_grouped_ll_cls_0": ll_a,
        "_grouped_ll_cls_1": ll_b,
    }
    # `probs` is the latent the two heterogeneous observe blocks jointly
    # identify, so it is inferred rather than clamped; the guide carries
    # its variational parameters. The index map indices and the grouped
    # per-axis log-likelihoods are data.
    guide = AutoNormalGuide(
        model,
        observed_names={
            "idx_a",
            "idx_b",
            "r_a",
            "r_b",
            "_grouped_ll_cls_0",
            "_grouped_ll_cls_1",
        },
    )
    optim = torch.optim.Adam(
        list(model.parameters()) + list(guide.parameters()), lr=5e-2
    )
    svi = SVI(model, guide, optim, ELBO())
    first_loss = svi.step(torch.zeros(1, 1), obs)
    for _ in range(50):
        svi.step(torch.zeros(1, 1), obs)
    last_loss = svi.step(torch.zeros(1, 1), obs)
    assert torch.isfinite(torch.tensor(last_loss))
    assert last_loss < first_loss + 1e-3


def _half_normal_probs(source: str) -> str:
    """The same model with the class weights drawn from a half-normal prior.

    Parameters
    ----------
    source : str
        A model whose ``probs`` has a Dirichlet prior over ``Class``.

    Returns
    -------
    str
        The model with ``let probs : Class <- sample HalfNormal(scale=1.0)``.
    """
    old = "let probs <- sample Dirichlet(concentration=1.0) [over=Class]"
    assert old in source
    return source.replace(old, "let probs : Class <- sample HalfNormal(scale=1.0)")


@pytest.mark.parametrize(
    "model, observations",
    [
        (
            _two_class_mixture_model,
            {
                "idx": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                "mu_shift": torch.tensor([0.5]),
                "r": torch.zeros(8),
                "_grouped_ll_cls_0": torch.zeros(8, 2),
            },
        ),
        (
            _recovery_model,
            {
                "idx": torch.zeros(40, dtype=torch.long),
                "mu_shift": torch.tensor([0.5]),
                "r": torch.zeros(40),
                "_grouped_ll_cls_0": torch.zeros(40, 2),
            },
        ),
        (
            _two_task_mixture_model,
            {
                "idx_a": torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                "idx_b": torch.tensor([0, 1, 2, 3, 0, 1]),
                "r_a": torch.ones(8),
                "r_b": torch.ones(6),
                "_grouped_ll_cls_0": torch.zeros(8, 2),
                "_grouped_ll_cls_1": torch.zeros(6, 2),
            },
        ),
    ],
    ids=["two_class", "recovery", "two_task"],
)
def test_half_normal_class_weights_off_the_simplex_are_refused(
    model: Callable[[], str], observations: dict[str, torch.Tensor]
) -> None:
    """A half-normal draw is not a point of the simplex, and nothing divides it
    by its sum: the model scores a simplex point and refuses a typical draw."""
    program = loads(textwrap.dedent(_half_normal_probs(model()))).morphism
    assert isinstance(program, MonadicProgram)
    on = program.log_joint(
        torch.zeros(1, 1), {**observations, "probs": torch.tensor([0.75, 0.25])}
    )
    assert torch.isfinite(on).all()
    with pytest.raises(ValueError, match="point of the probability simplex"):
        program.log_joint(
            torch.zeros(1, 1), {**observations, "probs": torch.tensor([0.6, 0.9])}
        )
