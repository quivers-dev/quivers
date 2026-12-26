"""A marginalized chain with Gaussian messages: the Kalman filter in ``marginalize``.

A chain whose transition is Normal or MultivariateNormal with a location
affine in the previous state, and whose observations are Gaussian with
locations affine in the next state, has its states summed out exactly by
the Kalman filter. The oracle is a float64 Kalman filter written here with
``torch.distributions`` and an explicit gain, independent of the library's
kernels. Tolerances are fixed in advance:

* the reference machine runs in float64 and is compared at ``abs=1e-10``
  (the oracle and the kernels are both backward-stable recursions over
  at most twelve positions of systems with condition numbers below 1e2);
* the compiled runtime, given float64 parameters and data, runs in
  float64 and is compared at the same ``abs=1e-10``.

Each comparison is paired with a wrong oracle (the transition transposed,
the observations reversed) that the same tolerance rejects.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D

from quivers.continuous import LearnedFunction, LinearSource
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference import trace
from quivers.qiec.entries import EntryRun

_F64 = torch.float64
_REFERENCE = 1e-10
_COMPILED = 1e-10

# ---------------------------------------------------------------------------
# A model with learned affine maps and isotropic noise


LEARNED = """
object Driver : Real 1
object State : Real 2
object Obs : Real 2
object Scale : Real 1

morphism transition : Driver * State -> State [role=function]
morphism emission : State -> Obs [role=function]

program step(u_t, s_prev) : Driver * State -> State
    let mean = transition(u_t, s_prev)
    marginalize s : State <- Normal(loc=mean, scale=q)
        let center = emission(s)
        observe o <- Normal(loc=center, scale=r)
    return s

define chain = scan(step{REVERSE})

program ssm : Driver -> Scale
    let q <- sample HalfNormal(scale=1.0)
    let r <- sample HalfNormal(scale=1.0)
    let path <- apply chain [q, r]
    return q

export ssm
"""

A = torch.tensor([[0.8, 0.1], [-0.2, 0.7]], dtype=_F64)
B = torch.tensor([[0.5], [-0.3]], dtype=_F64)
B_SHIFT = torch.tensor([0.1, 0.0], dtype=_F64)
C = torch.tensor([[1.0, 0.5], [0.0, 1.0]], dtype=_F64)
C_SHIFT = torch.tensor([0.0, 0.2], dtype=_F64)
Q, R = 0.4, 0.3
LENGTH = 12


def _compiled(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _joint(run: EntryRun) -> float:
    assert run.log_joint is not None
    return float(run.log_joint)


def _learned(*, reverse: bool = False) -> str:
    return LEARNED.replace("{REVERSE}", ", reverse=true" if reverse else "")


def _kalman(
    u: torch.Tensor,
    o: torch.Tensor,
    transition: torch.Tensor = A,
    q: float = Q,
    r: float = R,
) -> torch.Tensor:
    """log p(o | u) by a float64 Kalman filter from s_{-1} = 0."""
    mean = torch.zeros(2, dtype=_F64)
    covariance = torch.zeros(2, 2, dtype=_F64)
    total = torch.zeros((), dtype=_F64)
    eye = torch.eye(2, dtype=_F64)
    for t in range(u.shape[0]):
        mean = transition @ mean + B @ u[t] + B_SHIFT
        covariance = transition @ covariance @ transition.T + q * q * eye
        innovation = C @ covariance @ C.T + r * r * eye
        center = C @ mean + C_SHIFT
        total = total + D.MultivariateNormal(center, innovation).log_prob(o[t])
        gain = covariance @ C.T @ torch.linalg.inv(innovation)
        mean = mean + gain @ (o[t] - center)
        covariance = covariance - gain @ innovation @ gain.T
    return total


def _scale_prior(q: float = Q, r: float = R) -> float:
    half = D.HalfNormal(torch.tensor(1.0, dtype=_F64))
    return float(
        half.log_prob(torch.tensor(q, dtype=_F64))
        + half.log_prob(torch.tensor(r, dtype=_F64))
    )


def _series(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    u = torch.randn(LENGTH, 1, generator=generator, dtype=_F64)
    o = torch.randn(LENGTH, 2, generator=generator, dtype=_F64)
    return u, o


def _host(value: torch.Tensor) -> float | tuple:
    return float(value) if value.dim() == 0 else tuple(_host(row) for row in value)


def _weights() -> dict[str, torch.Tensor]:
    return {
        "transition_param_weight": torch.cat([B, A], dim=1),
        "transition_param_bias": B_SHIFT,
        "emission_param_weight": C,
        "emission_param_bias": C_SHIFT,
    }


def _set_weights(model: torch.nn.Module) -> None:
    """Set the learned maps to the known matrices, in float64."""
    model.double()
    found = 0
    for path, module in model.named_modules():
        name = path.split(".")[-1]
        if not isinstance(module, LearnedFunction):
            continue
        assert isinstance(module.source, LinearSource)
        linear = module.source.linear
        with torch.no_grad():
            if name == "_function_transition":
                linear.weight.copy_(torch.cat([B, A], dim=1))
                linear.bias.copy_(B_SHIFT)
                found += 1
            elif name == "_function_emission":
                linear.weight.copy_(C)
                linear.bias.copy_(C_SHIFT)
                found += 1
    assert found == 2


def test_the_reference_machine_equals_the_kalman_filter() -> None:
    u, o = _series(seed=1)
    run = loads(_learned()).run(
        "ssm",
        data={
            "driver": _host(u),
            "o": _host(o),
            **{k: _host(v) for k, v in _weights().items()},
        },
        sites={"q": Q, "r": R},
        seed=0,
    )
    expected = _scale_prior() + float(_kalman(u, o))
    assert _joint(run) == pytest.approx(expected, abs=_REFERENCE)
    transposed = _scale_prior() + float(_kalman(u, o, A.T))
    assert _joint(run) != pytest.approx(transposed, abs=_REFERENCE)


def test_the_compiled_runtime_equals_the_kalman_filter() -> None:
    u, o = _series(seed=2)
    model = _compiled(_learned())
    _set_weights(model)
    got = model.log_joint(
        u[None],
        {
            "q": torch.tensor([[Q]], dtype=_F64),
            "r": torch.tensor([[R]], dtype=_F64),
            "o": o[None],
        },
    )
    expected = _scale_prior() + float(_kalman(u, o))
    assert float(got[0]) == pytest.approx(expected, abs=_COMPILED)
    swapped = _scale_prior() + float(_kalman(u, o, q=R, r=Q))
    assert float(got[0]) != pytest.approx(swapped, abs=_COMPILED)


def test_a_reversed_chain_visits_the_positions_last_first_on_both_paths() -> None:
    u, o = _series(seed=3)
    source = _learned(reverse=True)
    expected = _scale_prior() + float(_kalman(u.flip(0), o.flip(0)))
    forward = _scale_prior() + float(_kalman(u, o))
    run = loads(source).run(
        "ssm",
        data={
            "driver": _host(u),
            "o": _host(o),
            **{k: _host(v) for k, v in _weights().items()},
        },
        sites={"q": Q, "r": R},
        seed=0,
    )
    assert _joint(run) == pytest.approx(expected, abs=_REFERENCE)
    assert _joint(run) != pytest.approx(forward, abs=_REFERENCE)
    model = _compiled(source)
    _set_weights(model)
    got = model.log_joint(
        u[None],
        {
            "q": torch.tensor([[Q]], dtype=_F64),
            "r": torch.tensor([[R]], dtype=_F64),
            "o": o[None],
        },
    )
    assert float(got[0]) == pytest.approx(expected, abs=_COMPILED)


def test_compiled_gradients_match_autograd_on_the_oracle() -> None:
    u, o = _series(seed=4)
    model = _compiled(_learned())
    _set_weights(model)
    q = torch.tensor([[Q]], dtype=_F64, requires_grad=True)
    r = torch.tensor([[R]], dtype=_F64, requires_grad=True)
    model.log_joint(u[None], {"q": q, "r": r, "o": o[None]}).sum().backward()
    q64 = torch.tensor(Q, dtype=_F64, requires_grad=True)
    r64 = torch.tensor(R, dtype=_F64, requires_grad=True)
    half = D.HalfNormal(torch.tensor(1.0, dtype=_F64))
    (half.log_prob(q64) + half.log_prob(r64) + _kalman(u, o, q=q64, r=r64)).backward()  # type: ignore[arg-type]
    assert q.grad is not None and r.grad is not None
    assert q64.grad is not None and r64.grad is not None
    assert float(q.grad) == pytest.approx(float(q64.grad), rel=1e-9)
    assert float(r.grad) == pytest.approx(float(r64.grad), rel=1e-9)
    # The gradient in q is not the gradient in r.
    assert float(q.grad) != pytest.approx(float(r64.grad), rel=1e-9)


def test_the_trace_records_the_log_marginal_and_no_state_sites() -> None:
    u, o = _series(seed=5)
    model = _compiled(_learned())
    _set_weights(model)
    recorded = trace(
        model,
        u[None],
        observations={
            "q": torch.tensor([[Q]], dtype=_F64),
            "r": torch.tensor([[R]], dtype=_F64),
            "o": o[None],
        },
    )
    assert not any(name.startswith("s@") or name == "s" for name in recorded.sites)
    path = recorded.sites["path"].value
    assert isinstance(path, torch.Tensor)
    assert float(path.reshape(())) == pytest.approx(float(_kalman(u, o)), abs=_COMPILED)


# ---------------------------------------------------------------------------
# A model with explicit matrices, a learned first state, and full covariances


MATRICES = """
object State : Real 3
object Obs : Real 2
object Out : Real 3
object K : FinSet 3
object J : FinSet 2

program kf_step(y_t, s_prev) : Obs * State -> State
    let mean = matmul(transition, s_prev) + shift
    marginalize s : State <- MultivariateNormal(loc=mean, scale_tril=noise)
        let center = matmul(loading, s)
        observe y_t <- MultivariateNormal(loc=center, covariance_matrix=readout)
    return s

define chain = scan(kf_step, init=s0)

program kf : Obs -> Out
    let transition : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let shift <- sample Normal(loc=0.0, scale=1.0) [over=K]
    let noise : K <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=K]
    let loading : J <- sample Normal(loc=0.0, scale=1.0) [over=K, iid_over=J]
    let readout : J <- sample Normal(loc=0.0, scale=1.0) [over=J, iid_over=J]
    let s0 <- sample Normal(loc=0.0, scale=1.0) [over=K]
    let path <- apply chain [transition, shift, noise, loading, readout, s0]
    return shift

export kf
"""


def _matrices(seed: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    transition = 0.5 * torch.randn(3, 3, generator=generator, dtype=_F64)
    shift = torch.randn(3, generator=generator, dtype=_F64)
    noise = torch.tril(0.3 * torch.randn(3, 3, generator=generator, dtype=_F64))
    noise.diagonal().copy_(torch.rand(3, generator=generator, dtype=_F64) + 0.5)
    loading = torch.randn(2, 3, generator=generator, dtype=_F64)
    root = torch.randn(2, 2, generator=generator, dtype=_F64)
    readout = root @ root.T + 0.5 * torch.eye(2, dtype=_F64)
    s0 = torch.randn(3, generator=generator, dtype=_F64)
    y = torch.randn(6, 2, generator=generator, dtype=_F64)
    values = {
        "transition": transition,
        "shift": shift,
        "noise": noise,
        "loading": loading,
        "readout": readout,
        "s0": s0,
    }
    return values, y


def _matrix_kalman(values: dict[str, torch.Tensor], y: torch.Tensor) -> float:
    """From the point s0: predict with F, c, L L^T; update with H, R."""
    f, c, l, h, r = (
        values[name] for name in ("transition", "shift", "noise", "loading", "readout")
    )
    mean, covariance = values["s0"], torch.zeros(3, 3, dtype=_F64)
    total = 0.0
    for t in range(y.shape[0]):
        mean = f @ mean + c
        covariance = f @ covariance @ f.T + l @ l.T
        innovation = h @ covariance @ h.T + r
        total += float(D.MultivariateNormal(h @ mean, innovation).log_prob(y[t]))
        gain = covariance @ h.T @ torch.linalg.inv(innovation)
        mean = mean + gain @ (y[t] - h @ mean)
        covariance = covariance - gain @ innovation @ gain.T
    return total


def _matrix_prior(values: dict[str, torch.Tensor]) -> float:
    standard = D.Normal(torch.tensor(0.0, dtype=_F64), 1.0)
    return sum(float(standard.log_prob(value).sum()) for value in values.values())


def test_full_covariances_and_a_given_first_state_on_both_paths() -> None:
    values, y = _matrices(seed=6)
    expected = _matrix_prior(values) + _matrix_kalman(values, y)
    wrong = dict(values, transition=values["transition"].T)
    wrong_value = _matrix_prior(wrong) + _matrix_kalman(wrong, y)
    program = loads(MATRICES)
    run = program.run(
        "kf",
        data={"obs": _host(y)},
        sites={name: _host(value) for name, value in values.items()},
        seed=0,
    )
    assert _joint(run) == pytest.approx(expected, abs=_REFERENCE)
    other = program.run(
        "kf",
        data={"obs": _host(y)},
        sites={name: _host(value) for name, value in wrong.items()},
        seed=0,
    )
    assert _joint(other) == pytest.approx(wrong_value, abs=_REFERENCE)
    assert _joint(run) != pytest.approx(wrong_value, abs=_REFERENCE)
    got = _compiled(MATRICES).log_joint(
        y[None], {name: value[None] for name, value in values.items()}
    )
    assert float(got[0]) == pytest.approx(expected, abs=_COMPILED)


# ---------------------------------------------------------------------------
# AR(1) with a missing sample: time-varying spreads and observation weights


AR1 = """
object Driver : Real 2
object Level : Real 1
object Out : Real 1

program ar_step(u_t, x_prev) : Driver * Level -> Level
    let mean = rho * x_prev
    let kept = u_t[0]
    let spread = u_t[1]
    marginalize x : Level <- Normal(loc=mean, scale=spread)
        observe y <- Normal(loc=x, scale=0.0) [weights=kept]
    return x

define chain = scan(ar_step)

program ar : Driver -> Out
    let rho <- sample HalfNormal(scale=1.0)
    let path <- apply chain [rho]
    return rho

export ar
"""

# The first position's spread is the stationary standard deviation, so
# x_0 ~ N(0, 4/3) from the zero state; y_1 is missing (weight zero).
_DRIVER = ((1.0, math.sqrt(4.0 / 3.0)), (0.0, 1.0), (1.0, 1.0))
_LEVELS = (2.0, 0.0, 0.5)


def _gaps_fixture() -> float:
    """log N(2; 0, 4/3) + log N(0.5; 0.5, 1.25)."""
    first = -0.5 * math.log(2 * math.pi * 4.0 / 3.0) - 2.0**2 / (2 * 4.0 / 3.0)
    return first - 0.5 * math.log(2 * math.pi * 1.25)


def _rho_prior(rho: float) -> float:
    return math.log(math.sqrt(2 / math.pi)) - rho * rho / 2


def test_the_ar1_with_a_missing_sample_fixture_on_both_paths() -> None:
    program = loads(AR1)
    run = program.run(
        "ar",
        data={"driver": _DRIVER, "y": tuple((value,) for value in _LEVELS)},
        sites={"rho": 0.5},
        seed=0,
    )
    expected = _rho_prior(0.5) + _gaps_fixture()
    assert _joint(run) == pytest.approx(expected, abs=_REFERENCE)
    got = _compiled(AR1).log_joint(
        torch.tensor([_DRIVER], dtype=_F64),
        {
            "rho": torch.tensor([[0.5]], dtype=_F64),
            "y": torch.tensor([_LEVELS], dtype=_F64)[..., None],
        },
    )
    assert float(got[0]) == pytest.approx(expected, abs=_COMPILED)
    # Scoring the gap's placeholder at weight one is another quantity.
    scored = tuple((1.0, spread) for _, spread in _DRIVER)
    other = program.run(
        "ar",
        data={"driver": scored, "y": tuple((value,) for value in _LEVELS)},
        sites={"rho": 0.5},
        seed=0,
    )
    assert _joint(other) != pytest.approx(expected, abs=_REFERENCE)


# ---------------------------------------------------------------------------
# Refusals, on the compiled runtime and in the checked elaboration


def _refused(source: str, kind: str) -> None:
    with pytest.raises(CompileError, match=kind):
        loads(source)
    with pytest.raises(QiecDiagnosticError, match=kind):
        lower_qvr_to_qiec(parse(source))


BASE = _learned()


def test_the_base_model_of_the_refusals_is_admitted() -> None:
    loads(BASE)
    lower_qvr_to_qiec(parse(BASE))


@pytest.mark.parametrize(
    ("edit", "kind"),
    [
        (
            ("Normal(loc=mean, scale=q)", "Poisson(rate=mean)"),
            "scan:marginal:family:step",
        ),
        (
            (
                "observe o <- Normal(loc=center, scale=r)",
                "observe o <- Poisson(rate=center)",
            ),
            "scan:marginal:family:step",
        ),
        (
            (
                "let mean = transition(u_t, s_prev)",
                "let mean = tanh(transition(u_t, s_prev))",
            ),
            "scan:marginal:affine:step",
        ),
        (
            ("let mean = transition(u_t, s_prev)", "let mean = s_prev * s_prev"),
            "scan:marginal:affine:step",
        ),
        (
            (
                "    marginalize s : State <- Normal(loc=mean, scale=q)",
                "    let wide = exp(s_prev)\n"
                "    marginalize s : State <- Normal(loc=mean, scale=wide)",
            ),
            "scan:marginal:affine:step",
        ),
        (
            ("let center = emission(s)", "let center = emission(s_prev)"),
            "scan:marginal:affine:step",
        ),
        (
            (
                "observe o <- Normal(loc=center, scale=r)",
                "observe o <- Normal(loc=center, scale=s)",
            ),
            "scan:marginal:affine:step",
        ),
    ],
)
def test_forms_outside_the_kalman_filter_are_refused_by_code(
    edit: tuple[str, str], kind: str
) -> None:
    old, new = edit
    assert old in BASE
    _refused(BASE.replace(old, new), kind)
