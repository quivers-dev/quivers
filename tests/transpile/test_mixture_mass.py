"""A mixture whose weights do not sum to one, on every runtime that runs here.

``MixtureNormal`` is the measure ``sum_k w_k Normal(loc_k, scale_k)``, of
mass ``sum_k w_k``, and an ``observe`` step divides that mass out. The
transpiler states this once, through the family record's
``mass_parameter``: the step's normalization of the measure is the family
with its weights divided by their sum. Pyro and PyMC run in process, so
their programs are pinned here against the reference machine, the
compiled runtime and the hand-computed normalized mixture, at weights
``[1, 3]``, which sum to four. The weights are a program input, so no
target can see that they were already normalized.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from types import ModuleType

import numpy as np
import pymc
import pyro
import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.transpile._entry import available_targets, transpile

_SOURCE = """object Row : FinSet 3
object Component : FinSet 2

object Values : Real 1

program mix(w : Real[Fin Component], m : Real[Fin Component], s : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- MixtureNormal(weights=w, loc=m, scale=s)
    return y

export mix
"""

_WEIGHTS = (1.0, 3.0)
_MEANS = (-1.0, 2.0)
_SCALES = (0.5, 2.0)
_RESPONSES = (0.3, -1.2, 2.5)
_LATENT = 0.4

#: The binding of the divided weights each target writes, spaces removed.
#: JAGS and WebPPL compute it entry by entry, reading the whole vector in
#: the sum.
_DIVIDED: dict[str, str] = {
    "pyro": "weights_mass=w/torch.sum(torch.as_tensor(w))",
    "pymc": "weights_mass=w/pymc.math.sum(w)",
    "stan": "weights_mass=to_vector(to_vector(w)/sum(w));",
    "jags": "weights_mass[m_Component]<-w[m_Component]/sum(w)",
    "numpyro": "weights_mass=w/jnp.sum(w)",
    "edward2": "weights_mass=w/tf.reduce_sum(w)",
    "webppl": "weights_mass=mapIndexed(function(__i_1,_){returnw[__i_1]/sum(w);}",
}


@pytest.fixture(autouse=True)
def float64_default() -> Iterator[None]:
    """Make float64 torch's default dtype, as the runtime computes in it.

    Generated Pyro builds its literal parameters with the default dtype.

    Yields
    ------
    None
        Control returns to the test with float64 as the default.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _normal_log_density(x: float, loc: float, scale: float) -> float:
    """The normal log density, written out.

    Parameters
    ----------
    x : float
        The point.
    loc : float
        The mean.
    scale : float
        The standard deviation.

    Returns
    -------
    float
        The log density.
    """
    return (
        -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2 * math.pi)
    )


def _expected(weights: tuple[float, ...]) -> float:
    """The log joint of ``mix``, by hand, with the mixture normalized.

    Parameters
    ----------
    weights : tuple[float, ...]
        The mixture weights, of any positive sum.

    Returns
    -------
    float
        ``log N(a; 0, 1) + sum_n log sum_k (w_k / sum w) N(y_n; m_k, s_k)``.
    """
    total = sum(weights)
    return _normal_log_density(_LATENT, 0.0, 1.0) + sum(
        math.log(
            sum(
                (w / total) * math.exp(_normal_log_density(y, m, s))
                for w, m, s in zip(weights, _MEANS, _SCALES, strict=True)
            )
        )
        for y in _RESPONSES
    )


def _reference(weights: tuple[float, ...]) -> float:
    """The reference machine's log joint at the latent.

    Parameters
    ----------
    weights : tuple[float, ...]
        The mixture weights.

    Returns
    -------
    float
        The log joint.
    """
    run = loads(_SOURCE).run(
        "mix",
        data={"w": weights, "m": _MEANS, "s": _SCALES, "y": _RESPONSES},
        sites={"a": _LATENT},
        seed=0,
    )
    assert run.log_joint is not None
    return float(run.log_joint)


def _compiled(weights: tuple[float, ...]) -> float:
    """The compiled runtime's log joint at the latent.

    Parameters
    ----------
    weights : tuple[float, ...]
        The mixture weights.

    Returns
    -------
    float
        The log joint.
    """
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(
        torch.zeros((1, 1), dtype=torch.float64),
        {
            "w": torch.tensor(weights, dtype=torch.float64),
            "m": torch.tensor(_MEANS, dtype=torch.float64),
            "s": torch.tensor(_SCALES, dtype=torch.float64),
            "y": torch.tensor(_RESPONSES, dtype=torch.float64),
            "a": torch.tensor(_LATENT, dtype=torch.float64),
        },
    )
    return float(joint.sum())


def _pyro(weights: tuple[float, ...]) -> float:
    """Generated Pyro's log joint at the latent.

    Parameters
    ----------
    weights : tuple[float, ...]
        The mixture weights.

    Returns
    -------
    float
        The trace's log probability.
    """
    namespace: dict[str, ModuleType | Callable[..., torch.Tensor]] = {"pyro": pyro}
    exec(transpile(parse(_SOURCE), target="pyro"), namespace)
    model = namespace["model"]
    assert callable(model)
    conditioned = pyro.poutine.condition(
        model, data={"a": torch.tensor(_LATENT, dtype=torch.float64)}
    )
    trace = pyro.poutine.trace(conditioned).get_trace(
        torch.tensor(weights, dtype=torch.float64),
        torch.tensor(_MEANS, dtype=torch.float64),
        torch.tensor(_SCALES, dtype=torch.float64),
        torch.tensor(_RESPONSES, dtype=torch.float64),
    )
    return float(trace.log_prob_sum())


def _pymc(weights: tuple[float, ...]) -> float:
    """Generated PyMC's log density at the latent.

    Parameters
    ----------
    weights : tuple[float, ...]
        The mixture weights.

    Returns
    -------
    float
        The model's log density.
    """
    namespace: dict[str, ModuleType | Callable[..., pymc.Model]] = {
        "pymc": pymc,
        "np": np,
    }
    exec(transpile(parse(_SOURCE), target="pymc").decode(), namespace)
    builder = namespace["build_model"]
    assert callable(builder)
    model = builder(
        y=np.array(_RESPONSES),
        w=np.array(weights),
        m=np.array(_MEANS),
        s=np.array(_SCALES),
    )
    return float(model.compile_logp(sum=True)({"a": np.array(_LATENT)}))


_RUNTIMES: dict[str, Callable[[tuple[float, ...]], float]] = {
    "reference": _reference,
    "compiled": _compiled,
    "pyro": _pyro,
    "pymc": _pymc,
}


@pytest.mark.parametrize("runtime", sorted(_RUNTIMES))
def test_unnormalized_weights_give_the_normalized_mixture(runtime: str) -> None:
    """Weights summing to four score as the mixture of their quarters."""
    score = _RUNTIMES[runtime](_WEIGHTS)
    assert score == pytest.approx(_expected(_WEIGHTS), abs=1e-9)
    # Control: reading the weights as already normalized gives another
    # number, so the pin tells the two readings apart.
    unnormalized = _normal_log_density(_LATENT, 0.0, 1.0) + sum(
        math.log(
            sum(
                w * math.exp(_normal_log_density(y, m, s))
                for w, m, s in zip(_WEIGHTS, _MEANS, _SCALES, strict=True)
            )
        )
        for y in _RESPONSES
    )
    assert abs(score - unnormalized) > 1.0


@pytest.mark.parametrize("runtime", sorted(_RUNTIMES))
def test_scaling_the_weights_leaves_the_score(runtime: str) -> None:
    """The mass is linear in the weights, so scaling them changes nothing."""
    scaled = tuple(7.5 * w for w in _WEIGHTS)
    assert _RUNTIMES[runtime](scaled) == pytest.approx(
        _RUNTIMES[runtime](_WEIGHTS), abs=1e-9
    )


@pytest.mark.parametrize("target", sorted(_DIVIDED))
def test_each_target_divides_the_weights_by_their_sum(target: str) -> None:
    """The emitted program binds the weights divided by their sum once."""
    rendered = "".join(transpile(parse(_SOURCE), target=target).decode().split())
    assert _DIVIDED[target] in rendered
    assert (
        rendered.count("weights_mass=") + rendered.count("weights_mass[m_Component]<-")
        == 1
    )
    # Control: a sum read at the loop's entry is that entry, not the total.
    assert "sum(w[" not in rendered


_SPREAD = """object Row : FinSet 2

object Values : Real 1

program spread(w : Real[Fin Row], y : Real[Fin Row]) : Row -> Values
    let p = w / sum(w)
    observe y : Row <- Normal(loc=p, scale=1.0)
    return y

export spread
"""

#: The binding ``p = w / sum(w)`` each target writes, spaces removed. A
#: target that computes the binding one entry at a time reads the entry of
#: ``w`` and the whole of ``w`` in the sum.
_SPREAD_BINDINGS: dict[str, str] = {
    "stan": "p[m_Row]=w[m_Row]/sum(w);",
    "jags": "p[m_Row]<-w[m_Row]/sum(w)",
    "bugs": "p[m_Row]<-w[m_Row]/sum(w)",
    "pymc": "p=w/pymc.math.sum(w)",
    "pyro": "p=w/torch.sum(torch.as_tensor(w))",
    "numpyro": "p=w/jnp.sum(w)",
    "turing": "p=w./sum(w)",
    "gen": "p=w./sum(w)",
    "church": "(definep(map(lambda(m_Row)(/(list-refwm_Row)(sumw)))(iota2)))",
    "edward2": "p=w/tf.reduce_sum(w)",
    "webppl": "returnw[__i_1]/sum(w);",
}


def test_every_target_is_pinned_for_the_plated_division() -> None:
    """The pins below cover every target the transpiler renders."""
    assert set(_SPREAD_BINDINGS) == set(available_targets())


@pytest.mark.parametrize("target", sorted(_SPREAD_BINDINGS))
def test_a_plated_binding_reads_the_whole_vector_in_its_sum(target: str) -> None:
    """``w / sum(w)`` bound over the plate of ``w`` divides each entry by the
    total, on every target, whether it computes the binding whole or one
    entry at a time."""
    rendered = "".join(transpile(parse(_SPREAD), target=target).decode().split())
    assert _SPREAD_BINDINGS[target] in rendered
    # Control: a sum read at the loop's entry is that entry, not the total.
    for entry in ("sum(w[", "(sum(list-refw", "sum_last(w["):
        assert entry not in rendered


_DRAWN = """object Row : FinSet 3
object Component : FinSet 2

object Values : Real 1

program drawn(m : Real[Fin Component], s : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    let w <- sample Dirichlet(concentration=1.0) [over=Component]
    observe y : Row <- MixtureNormal(weights=w, loc=m, scale=s)
    return y

export drawn
"""

#: The divided weights of a drawn weight vector, spaces removed. A drawn
#: vector carries its event axis, so a target may reduce it through a
#: runtime helper; the entry and the whole vector are still read apart.
_DRAWN_BINDINGS: dict[str, str] = {
    "stan": "weights_mass=to_vector(to_vector(w)/sum(w));",
    "jags": "weights_mass[1:2]<-w/sum(w)",
    "pymc": "weights_mass=w/pymc.math.sum(w,axis=-1)",
    "pyro": "weights_mass=w/torch.sum(torch.as_tensor(w),dim=-1)",
    "numpyro": "weights_mass=w/jnp.sum(w,axis=-1)",
    "turing": "weights_mass=w./dropdims(sum(w,dims=1),dims=1)",
    "gen": "weights_mass=w./dropdims(sum(w,dims=1),dims=1)",
    "edward2": "weights_mass=w/tf.reduce_sum(w,axis=-1)",
    "webppl": 'return_qvr_bcast("/",w[__i_1],_qvr_sum_last(w));',
}


@pytest.mark.parametrize("target", sorted(_DRAWN_BINDINGS))
def test_drawn_weights_are_divided_by_their_whole_sum(target: str) -> None:
    """A Dirichlet draw as mixture weights is divided by its total."""
    rendered = "".join(transpile(parse(_DRAWN), target=target).decode().split())
    assert _DRAWN_BINDINGS[target] in rendered
    # Control: a reduction read at the loop's entry is that entry.
    for entry in ("sum(w[", "sum_last(w["):
        assert entry not in rendered
