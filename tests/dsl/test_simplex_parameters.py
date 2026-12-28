"""A parameter constrained to the simplex takes a point of it, on every runtime.

``Categorical``, ``Multinomial``, ``OneHotCategorical`` and
``RelaxedOneHotCategorical`` declare ``probs`` with the registry constraint
``simplex``. A vector whose entries do not sum to one is refused, naming
its sum, on the reference machine in exact, ``float64`` and ``float32``
numbers and on the compiled runtime; it is never divided by its sum. The
floating tolerance is the bound `quivers._simplex` derives for a vector
normalized in the run's precision, pinned here, so a ``float32`` softmax
row of 280 entries passes and a vector just outside the bound does not.
The vectors here are bound to names, so they reach the run; a vector
written as literals in the argument is judged when the module is checked
(``tests/dsl/test_literal_simplex.py``).

The ``weights`` of ``MixtureNormal`` are nonnegative, not a simplex point:
the mixture is the measure of its weights, with density the weighted sum
of its components' and mass the weights' sum, on both runtimes, and a
``sample`` or ``observe`` step divides the mass out.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from quivers._simplex import demand_simplex, simplex_sum_bound, unit_roundoff
from quivers.continuous._multinomial import Multinomial
from quivers.continuous._zip_hurdle import MixtureNormal
from quivers.continuous.programs import MonadicProgram
from quivers.core.exact import RationalTensor
from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.program_runtime import computation_runtime

_DOMAINS = (
    NumberDomain(real="float64"),
    NumberDomain(real="float32"),
    NumberDomain(real="rational"),
)

_SINGLE = """\
define mass() : Real !{} =
    let law = [0.25, 0.125, 0.125]
    return exp(weight_value(log_prob(Categorical(probs=law), 0)))

define normalized_mass() : Real !{} =
    return exp(weight_value(log_prob(Categorical(probs=[0.5, 0.25, 0.25]), 0)))

define normalized_log_mass() : LogWeight !{} =
    return log_mass(Categorical(probs=[0.5, 0.25, 0.25]))

define truncated_log_mass() : LogWeight !{} =
    let law = [0.25, 0.125, 0.125]
    return log_mass(Categorical(probs=law))

define soft(x : Real[Fin 280], k : Int) : Real !{} =
    return weight_value(log_prob(Categorical(probs=softmax(x)), k))

define counts() : Real !{} =
    let law = [0.25, 0.25]
    return weight_value(log_prob(Multinomial(total_count=2, probs=law), [1, 1]))

define one_hot() : Real !{} =
    let law = [0.25, 0.25]
    return weight_value(log_prob(OneHotCategorical(probs=law), [1, 0]))

define relaxed() : Real !{} =
    let law = [0.25, 0.25]
    return weight_value(log_prob(RelaxedOneHotCategorical(temperature=0.5, probs=law), [0.5, 0.5]))
"""

_MARGINAL = """\
import std.weights as Weights

object Trial : FinSet 1

object Integers : Int

program half[s : Nat](law : Real[Fin s], seen : Fin 2) : Trial -> Integers
    let position = int(seen)
    marginalize z : s <- Categorical(probs=law)
        let outcome = for r : Fin 2. select(r == seen, 1.0, 0.0)
        observe seen <- Categorical(probs=outcome)
    return position

define weighed(law : Real[Fin 3], seen : Int) : Int * LogWeight !{} =
    handle score with Weights.weigh[Int] in
        half[3](law, from_int[Fin 2](seen))

define mass(seen : Int) : Real !{} =
    let run <- weighed([0.25, 0.125, 0.125], seen)
    return exp(weight_value(run[1]))

define normalized(seen : Int) : Real !{} =
    let run <- weighed([0.5, 0.25, 0.25], seen)
    return exp(weight_value(run[1]))
"""

_OBSERVED = """\
object Row : FinSet 3
object Class : FinSet 3
object Out : Real 1

program choose(law : Real[Fin 3]) : Row -> Out
    observe y : Row <- Categorical(probs=law)
    let total = sum(law)
    return total

export choose
"""

_PRIOR = """\
object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1

program mixture(pi : Real[Fin 2], emission : Real[Fin 2, Fin 2]) : Row -> Out
    marginalize z : Class <- Categorical(probs=pi)
        let row = emission[z]
        observe y : Row <- Categorical(probs=row)
    let total = sum(pi)
    return total

export mixture
"""

_EMISSION = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
_RESPONSES = torch.tensor([0, 1, 1])


def _refused(error: BaseException, total: str) -> None:
    """Assert that a refusal names the simplex and the vector's sum.

    Parameters
    ----------
    error : BaseException
        The refusal.
    total : str
        The sum the message must name.
    """
    text = str(error)
    assert "must be a point of the probability simplex" in text, text
    assert f"entries sum to {total}," in text, text


def test_the_floating_bound_is_the_derived_one() -> None:
    """``gamma_(2n-1)(u) + gamma_(n-1)(2**-53) (1 + gamma_(2n-1)(u))``, exactly."""
    u64 = Fraction(1, 2**53)
    u32 = Fraction(1, 2**24)
    assert unit_roundoff(torch.float64) == u64
    assert unit_roundoff(torch.float32) == u32

    def gamma(k: int, u: Fraction) -> Fraction:
        return k * u / (1 - k * u)

    for count, u in ((1, u64), (3, u64), (3, u32), (280, u32)):
        normalized = gamma(max(2 * count - 1, 1), u)
        expected = normalized + gamma(count - 1, u64) * (1 + normalized)
        assert simplex_sum_bound(count, u) == expected
    assert float(simplex_sum_bound(3, u64)) == 7.771561172376101e-16
    assert float(simplex_sum_bound(280, u32)) == 3.332010665293318e-05
    with pytest.raises(ValueError, match="at least one entry"):
        simplex_sum_bound(0, u64)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_vector_just_off_the_bound_is_refused_and_one_on_it_is_not(
    dtype: torch.dtype,
) -> None:
    """The bound is the tolerance: twice it outside is refused, half inside passes."""
    count = 4
    bound = float(simplex_sum_bound(count, unit_roundoff(dtype)))
    base = torch.full((count,), 0.25, dtype=torch.float64)
    inside = base.clone()
    inside[0] += bound / 2
    outside = base.clone()
    outside[0] += 2 * bound
    if dtype == torch.float64:
        demand_simplex(inside, "Categorical", "probs")
        with pytest.raises(ValueError, match="probability simplex"):
            demand_simplex(outside, "Categorical", "probs")
    else:
        # A float32 entry moves by at least half an ulp of 0.25, 2**-26,
        # which the float32 bound for four entries exceeds.
        shifted = torch.tensor([0.25, 0.25, 0.25, 0.25 + 8 * bound], dtype=dtype)
        with pytest.raises(ValueError, match="probability simplex"):
            demand_simplex(shifted, "Categorical", "probs")
        demand_simplex(torch.full((count,), 0.25, dtype=dtype), "Categorical", "probs")


def test_float32_softmax_rows_are_points_of_the_simplex() -> None:
    """Rows normalized in float32, softmax and division alike, all pass."""
    generator = torch.Generator().manual_seed(0)
    logits = 6.0 * torch.randn((512, 280), generator=generator, dtype=torch.float32)
    demand_simplex(torch.softmax(logits, dim=-1), "Categorical", "probs")
    weights = torch.rand((512, 280), generator=generator, dtype=torch.float32)
    demand_simplex(weights / weights.sum(-1, keepdim=True), "Categorical", "probs")


def test_an_exact_vector_must_sum_to_one_exactly() -> None:
    """In exact numbers the sum is compared with one by equality."""
    demand_simplex(
        RationalTensor([Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]),
        "Categorical",
        "probs",
    )
    with pytest.raises(ValueError) as refused:
        demand_simplex(
            RationalTensor(
                [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4) + Fraction(1, 10**30)]
            ),
            "Categorical",
            "probs",
        )
    assert "differs from one by more than zero" in str(refused.value)


@pytest.mark.parametrize("numbers", _DOMAINS, ids=lambda item: item.real)
def test_the_reference_machine_refuses_an_off_simplex_law(
    numbers: NumberDomain,
) -> None:
    """The truncated law ``[1/4, 1/8, 1/8]`` is refused naming its sum, in every domain."""
    module = loads(_SINGLE).qiec
    assert module is not None
    with pytest.raises(ExecutionFailure) as refused:
        run_named(
            module,
            "mass" if numbers.real != "rational" else "truncated_log_mass",
            numbers=numbers,
        )
    _refused(refused.value, "1/2" if numbers.real == "rational" else "0.5")


@pytest.mark.parametrize("numbers", _DOMAINS[:2], ids=lambda item: item.real)
def test_the_reference_machine_takes_a_simplex_point_as_given(
    numbers: NumberDomain,
) -> None:
    """A normalized law scores its own probability."""
    module = loads(_SINGLE).qiec
    assert module is not None
    value = run_named(module, "normalized_mass", numbers=numbers).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == pytest.approx(
        0.5, abs=1e-12 if numbers.real == "float64" else 1e-6
    )


def test_an_exact_simplex_point_has_mass_one() -> None:
    """In exact numbers a point of the simplex is a probability law."""
    module = loads(_SINGLE).qiec
    assert module is not None
    value = run_named(
        module, "normalized_log_mass", numbers=NumberDomain(real="rational")
    ).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == 0.0


def test_a_float32_softmax_law_runs_on_the_reference_machine() -> None:
    """A softmax of 280 float32 logits is a law, scored as torch scores it."""
    module = loads(_SINGLE).qiec
    assert module is not None
    generator = torch.Generator().manual_seed(1)
    x = 4.0 * torch.randn(280, generator=generator, dtype=torch.float32)
    value = run_named(
        module, "soft", (x, 7), numbers=NumberDomain(real="float32")
    ).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == pytest.approx(
        float(torch.log_softmax(x.double(), dim=-1)[7]), abs=1e-5
    )


@pytest.mark.parametrize(
    ("entry", "family"),
    [
        ("counts", "Multinomial"),
        ("one_hot", "OneHotCategorical"),
        ("relaxed", "RelaxedOneHotCategorical"),
    ],
)
def test_every_simplex_constrained_family_is_refused_off_it(
    entry: str, family: str
) -> None:
    """The rule follows the registry constraint, not the family's name."""
    module = loads(_SINGLE).qiec
    assert module is not None
    with pytest.raises(ExecutionFailure) as refused:
        run_named(module, entry, numbers=NumberDomain(real="float64"))
    assert f"{family} probs must be a point of the probability simplex" in str(
        refused.value
    )
    _refused(refused.value, "0.5")


def test_a_marginalized_truncated_law_is_refused() -> None:
    """The issue's program: a latent whose law sums to one half is refused."""
    module = loads(_MARGINAL).qiec
    assert module is not None
    numbers = NumberDomain(real="float64")
    with pytest.raises(ExecutionFailure) as refused:
        run_named(
            module,
            "mass",
            (0,),
            numbers=numbers,
            runtime=computation_runtime(module, "mass"),
        )
    _refused(refused.value, "0.5")
    value = run_named(
        module,
        "normalized",
        (0,),
        numbers=numbers,
        runtime=computation_runtime(module, "normalized"),
    ).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == pytest.approx(1.0, abs=1e-12)


def _compiled(source: str) -> MonadicProgram:
    """The compiled program of a source.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    MonadicProgram
        Its program.
    """
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def test_both_runtimes_refuse_an_observed_off_simplex_law() -> None:
    """An observation's law off the simplex is refused by both runtimes."""
    law = torch.tensor([0.25, 0.125, 0.125], dtype=torch.float64)
    data = {"law": law, "y": torch.tensor([0, 1, 2])}
    with pytest.raises(Exception) as reference:
        loads(_OBSERVED).run("choose", data=data, seed=0)
    _refused(reference.value, "0.5")
    with pytest.raises(ValueError) as compiled:
        _compiled(_OBSERVED).log_joint(torch.zeros((1, 1), dtype=torch.float64), data)
    _refused(compiled.value, "0.5")


def test_both_runtimes_score_an_observed_simplex_point_as_given() -> None:
    """The control: a normalized law scores the sum of its log probabilities."""
    law = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64)
    data = {"law": law, "y": torch.tensor([0, 1, 2])}
    expected = math.log(0.5) + 2 * math.log(0.25)
    run = loads(_OBSERVED).run("choose", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = _compiled(_OBSERVED).log_joint(
        torch.zeros((1, 1), dtype=torch.float64), data
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)


def test_both_runtimes_refuse_an_off_simplex_marginal_prior() -> None:
    """A marginalized latent's prior off the simplex is refused by both runtimes."""
    pi = torch.tensor([0.6, 0.6], dtype=torch.float64)
    data = {"pi": pi, "emission": _EMISSION, "y": _RESPONSES}
    with pytest.raises(Exception) as reference:
        loads(_PRIOR).run("mixture", data=data, seed=0)
    _refused(reference.value, "1.2")
    with pytest.raises(ValueError) as compiled:
        _compiled(_PRIOR).log_joint(torch.zeros((1, 1), dtype=torch.float64), data)
    _refused(compiled.value, "1.2")


def test_both_runtimes_agree_on_a_marginal_prior_on_the_simplex() -> None:
    """The control: the marginal of a normalized prior on both runtimes."""
    pi = torch.tensor([0.3, 0.7], dtype=torch.float64)
    data = {"pi": pi, "emission": _EMISSION, "y": _RESPONSES}
    expected = float(
        torch.logsumexp(
            torch.log(pi) + torch.log(_EMISSION[:, _RESPONSES]).sum(dim=1), dim=0
        )
    )
    run = loads(_PRIOR).run("mixture", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = _compiled(_PRIOR).log_joint(
        torch.zeros((1, 1), dtype=torch.float64), data
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)


def test_the_compiled_multinomial_is_refused_off_the_simplex() -> None:
    """The compiled ``Multinomial`` names itself and the sum."""
    with pytest.raises(ValueError) as refused:
        Multinomial(2, probs=torch.tensor([0.25, 0.25], dtype=torch.float64))
    assert "Multinomial probs must be a point of the probability simplex" in str(
        refused.value
    )
    counts = Multinomial(2, probs=torch.tensor([0.5, 0.5], dtype=torch.float64))
    assert float(counts.log_prob(torch.tensor([1.0, 1.0], dtype=torch.float64))) == (
        pytest.approx(math.log(0.5), abs=1e-12)
    )


_MIXTURES = """\
define density(x : Real) : Real !{} =
    return weight_value(log_prob(MixtureNormal(weights=[1.5, 0.5], loc=[0.0, 2.0], scale=[1.0, 0.5]), x))

define mass() : Real !{} =
    return weight_value(log_mass(MixtureNormal(weights=[1.5, 0.5], loc=[0.0, 2.0], scale=[1.0, 0.5])))

define unit_density(x : Real) : Real !{} =
    return weight_value(log_prob(MixtureNormal(weights=[0.75, 0.25], loc=[0.0, 2.0], scale=[1.0, 0.5]), x))

define unit_mass() : Real !{} =
    return weight_value(log_mass(MixtureNormal(weights=[0.75, 0.25], loc=[0.0, 2.0], scale=[1.0, 0.5])))
"""

_MIXTURE_OBSERVED = """\
object Row : FinSet 3
object Out : Real 1

program fit(w : Real[Fin 2]) : Row -> Out
    observe y : Row <- MixtureNormal(weights=w, loc=[0.0, 2.0], scale=[1.0, 0.5])
    let total = sum(w)
    return total

export fit
"""

_MIXTURE_DRAWN = """\
object Row : FinSet 4000
object Out : Real 1

program draw() : Row -> Out
    let x : Row <- sample MixtureNormal(weights=[3.0, 1.0], loc=[-10.0, 10.0], scale=[1.0, 1.0])
    return x

export draw
"""

_POINTS = (-0.5, 1.0, 2.25)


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


def _mixture_log_density(x: float, weights: tuple[float, float]) -> float:
    """The log density of the measure ``w_0 N(0, 1) + w_1 N(2, 0.5)``.

    Parameters
    ----------
    x : float
        The point.
    weights : tuple[float, float]
        The weights, of any positive sum.

    Returns
    -------
    float
        The log density, not divided by the weights' sum.
    """
    return math.log(
        weights[0] * math.exp(_normal_log_density(x, 0.0, 1.0))
        + weights[1] * math.exp(_normal_log_density(x, 2.0, 0.5))
    )


@pytest.mark.parametrize(
    ("density", "mass", "weights"),
    [("density", "mass", (1.5, 0.5)), ("unit_density", "unit_mass", (0.75, 0.25))],
)
def test_a_normal_mixture_is_the_measure_of_its_weights_on_both_runtimes(
    density: str, mass: str, weights: tuple[float, float]
) -> None:
    """Density ``sum_k w_k N_k`` and mass ``sum_k w_k``, whatever the weights' sum."""
    module = loads(_MIXTURES).qiec
    assert module is not None
    numbers = NumberDomain(real="float64")
    compiled = MixtureNormal(
        torch.tensor(weights, dtype=torch.float64),
        torch.tensor([0.0, 2.0], dtype=torch.float64),
        torch.tensor([1.0, 0.5], dtype=torch.float64),
    )
    for x in _POINTS:
        expected = _mixture_log_density(x, weights)
        reference = run_named(module, density, (x,), numbers=numbers).value
        assert isinstance(reference, torch.Tensor)
        assert float(reference) == pytest.approx(expected, abs=1e-12)
        native = compiled.log_prob(torch.tensor(x, dtype=torch.float64))
        assert float(native) == pytest.approx(expected, abs=1e-12)
    total = math.log(sum(weights))
    reference_mass = run_named(module, mass, numbers=numbers).value
    assert isinstance(reference_mass, torch.Tensor)
    assert float(reference_mass) == pytest.approx(total, abs=1e-12)
    assert float(compiled.log_normalizer()) == pytest.approx(total, abs=1e-12)


@pytest.mark.parametrize("weights", [(1.5, 0.5), (0.75, 0.25)])
def test_an_observed_normal_mixture_scores_its_normalized_density(
    weights: tuple[float, float],
) -> None:
    """An observation divides by the mass: both runtimes score the normalized law."""
    data = {
        "w": torch.tensor(weights, dtype=torch.float64),
        "y": torch.tensor(_POINTS, dtype=torch.float64),
    }
    total = sum(weights)
    expected = sum(_mixture_log_density(x, weights) - math.log(total) for x in _POINTS)
    run = loads(_MIXTURE_OBSERVED).run("fit", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = _compiled(_MIXTURE_OBSERVED).log_joint(
        torch.zeros((1, 1), dtype=torch.float64), data
    )
    assert float(compiled.sum()) == pytest.approx(expected, abs=1e-12)


def test_a_drawn_normal_mixture_picks_components_by_weight_on_both_runtimes() -> None:
    """A draw normalizes the mass: weights ``[3, 1]`` pick the first component 3/4 of the time."""
    run = loads(_MIXTURE_DRAWN).run("draw", seed=0)
    drawn = torch.as_tensor(run.value).reshape(-1)
    assert drawn.numel() == 4000
    # Four standard errors of a proportion of 3/4 over 4000 draws.
    tolerance = 4 * math.sqrt(0.75 * 0.25 / 4000)
    assert float((drawn < 0).double().mean()) == pytest.approx(0.75, abs=tolerance)
    torch.manual_seed(0)
    native = MixtureNormal(
        torch.tensor([3.0, 1.0], dtype=torch.float64),
        torch.tensor([-10.0, 10.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
    ).sample(torch.Size((4000,)))
    assert float((native < 0).double().mean()) == pytest.approx(0.75, abs=tolerance)


def test_a_widened_vector_keeps_the_tolerance_of_its_own_precision() -> None:
    """A float32 point promoted to float64 inside a family is judged in float32."""
    point = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32) + 1e-3
    point = point / point.sum()
    assert abs(float(point.double().sum()) - 1) > 7.8e-16
    counts = Multinomial(5, probs=point)
    assert counts._parameter.dtype == torch.float64
    assert torch.isfinite(counts.log_prob(torch.tensor([1.0, 2.0, 2.0])))
    with pytest.raises(ValueError, match="by more than 7.77e-16"):
        Multinomial(5, probs=point.double())
