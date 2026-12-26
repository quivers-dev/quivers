"""The plan is derived from the checked module, not from the source steps."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.dsl.ast_nodes.let_expressions import LetExprBinOp, LetExprCall, LetExprVar
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.program_runtime import run_program
from quivers.transpile.ir import (
    CSIntegerInterval,
    CSPositiveDefinite,
    CSRealMatrix,
    DimStatic,
    IRArgBroadcast,
    IRArgList,
    IRArgNumber,
    IRArgRef,
    IRCall,
    IRDataInput,
    IRDeterministic,
    IRMarginalize,
    IRObserve,
    IRReturn,
    IRSample,
    IRScore,
    LetExprAffineMap,
)
from quivers.transpile.plan import Lower
from tests.transpile._gallery_data import (
    _exported_value_parameters,
    _scalar_program_arguments,
)

REGRESSION = """\
object Resp : FinSet 5
object Values : Real 1

program prog : Resp -> Values
    let alpha <- sample Normal(loc=0.0, scale=5.0)
    let beta <- sample Normal(loc=0.0, scale=5.0)
    let mu = alpha + beta * x
    score penalty = -0.5 * alpha * alpha
    observe y : Resp <- Normal(loc=mu, scale=1.0)
    return alpha
export prog
"""

GROUPED = """\
object Item : FinSet 8
object Comp : FinSet 4
object Values : Real 1

program prog : Item -> Values
    let probs <- sample Dirichlet(concentration=1.0) [over=Comp]
    marginalize z : Comp <- Categorical(probs=probs) [over=Item, reduction=logsumexp]
        observe r : Item <- Normal(loc=0.0, scale=1.0) [via=idx]
    return probs
export prog
"""

GATED = """\
object Resp : FinSet 6
object Out : Real 1
program prog : Out -> Out
    let p <- sample Beta(concentration1=2.0, concentration0=2.0)
    let rate <- sample Gamma(concentration=2.0, rate=1.0)
    marginalize z : Resp <- Bernoulli(probs=p)
        let gated = real(z) * rate
        observe y : Resp <- Poisson(rate=gated)
    return rate
export prog
"""

KERNEL = """\
object Obs : Real 2
morphism kernel : Obs -> Obs [role=kernel] ~ Normal
program prog : Obs -> Obs
    let x <- sample kernel
    return x
export prog
"""

DETERMINISTIC = """\
object Obs : Real 1
program prog : Obs -> Obs
    let shifted = x + 2.0
    return shifted
export prog
"""

CATEGORICAL_LOGITS = """\
object Category : FinSet 3
program prog : Category -> Category
    observe y <- Categorical(logits=[-2.0, 0.5, 1.25])
    return y
export prog
"""

CATEGORICAL_LOGITS_MORPHISM = """\
object Category : FinSet 3
morphism prior : Category -> Category ~ Categorical(logits=[-2.0, 0.5, 1.25])
program prog : Category -> Category
    observe y <- prior
    return y
export prog
"""


def _kinds(body: tuple[object, ...]) -> list[str]:
    """The node kinds of a plan body, in order."""
    return [type(node).__name__ for node in body]


def test_a_matrix_family_declares_its_covariance_inputs() -> None:
    """The constructor's selected parameterization sets the input constraints."""
    fixture = Path(__file__).parent / "fixtures" / "families" / "matrixnormal.qvr"
    ir = Lower().forward(parse(fixture.read_text()))
    covariance = {
        item.name: tuple(
            axis.size for axis in item.plate.event_dims if isinstance(axis, DimStatic)
        )
        for item in ir.inputs
        if isinstance(item, IRDataInput)
        and isinstance(item.constraint, CSPositiveDefinite)
    }
    assert covariance == {
        "m_row_covariance": (3, 3),
        "m_col_covariance": (4, 4),
    }


def test_structured_inputs_keep_other_constructor_arguments() -> None:
    """A selected structured parameter never displaces a scalar parameter."""
    ir = Lower().forward(
        parse(
            """object Axis : FinSet 2
object Outcome : Real 2
program model(loc : Real[Fin Axis], factor : Real[Fin Axis, Fin Axis], tail : Real) : Axis -> Outcome
    let y <- sample MultivariateStudentT(loc=loc, scale_tril=factor, df=tail) [over=Axis]
    return y
export model
"""
        )
    )
    (sample,) = [item for item in ir.body if isinstance(item, IRSample)]
    arguments = dict(zip(sample.arg_names, sample.args, strict=True))
    assert set(arguments) == {"loc", "scale_tril", "df"}
    assert arguments["df"] == IRArgRef(name="tail", indices=())
    (factor,) = [
        item
        for item in ir.inputs
        if isinstance(item, IRDataInput) and item.name == "factor"
    ]
    assert isinstance(factor.constraint, CSRealMatrix)


def test_the_plan_reads_every_statement_off_the_computation() -> None:
    ir = Lower().forward(parse(REGRESSION))
    assert ir.name == "prog"
    assert ir.module.module
    assert _kinds(ir.body) == [
        "IRSample",
        "IRSample",
        "IRDeterministic",
        "IRScore",
        "IRObserve",
        "IRReturn",
    ]
    sample, _, mu, penalty, observe, returned = ir.body
    assert isinstance(sample, IRSample)
    assert sample.name == "alpha" and sample.family == "Normal"
    assert sample.arg_names == ("loc", "scale")
    assert isinstance(mu, IRDeterministic)
    assert mu.plate.batch_dims == (DimStatic(size=5, name="Resp"),)
    assert isinstance(penalty, IRScore)
    assert penalty.name == "penalty"
    assert isinstance(observe, IRObserve)
    assert observe.args == (IRArgRef(name="mu", indices=()), observe.args[1])
    assert observe.plate.batch_dims == (DimStatic(size=5, name="Resp"),)
    assert isinstance(returned, IRReturn)
    assert returned.names == ("alpha",)
    assert [(item.name, type(item.constraint).__name__) for item in ir.inputs] == [
        ("y", "CSReal"),
        ("x", "CSReal"),
    ]
    assert all(isinstance(item, IRDataInput) for item in ir.inputs)
    assert ir.inputs[1].plate.batch_dims == (DimStatic(size=5, name="Resp"),)


def test_target_plan_optimization_can_be_disabled() -> None:
    """The checked graph remains executable without a target plan."""

    source = parse(DETERMINISTIC)
    optimized = Lower().forward(source)
    unoptimized = Lower().forward(source, optimize=False)

    assert optimized.body
    assert unoptimized.body == ()
    assert unoptimized.name == optimized.name == "prog"
    assert unoptimized.module is None
    assert unoptimized.checked_module() == optimized.checked_module()

    reference = run_program(
        lower_qvr_to_qiec(source),
        "prog",
        data={"obs": (0.0,), "x": 3.0},
        sites={},
    )
    assert reference.value == 5.0
    assert reference.log_joint == 0.0


@pytest.mark.parametrize(
    ("target", "fragment"),
    [
        ("pyro", "Categorical(logits="),
        ("numpyro", "Categorical(logits="),
        ("pymc", "logit_p="),
        ("edward2", "Categorical(logits="),
        ("stan", "categorical_logit_lpmf(y+1 |"),
    ],
)
def test_categorical_logits_keep_the_target_parameterization(
    target: str, fragment: str
) -> None:
    rendered = transpile(parse(CATEGORICAL_LOGITS), target=target).decode()
    assert fragment in rendered


def test_categorical_morphism_init_keeps_its_named_parameterization() -> None:
    ir = Lower().forward(parse(CATEGORICAL_LOGITS_MORPHISM))
    guard, observe, returned = ir.body
    assert isinstance(guard, IRDeterministic)
    assert isinstance(guard.expr, LetExprCall)
    assert guard.expr.func == "finite_position"
    assert isinstance(returned, IRReturn)
    assert isinstance(observe, IRObserve)
    assert observe.arg_names == ("logits",)
    assert observe.args == (
        IRArgList(
            elements=(
                IRArgNumber(value=-2.0),
                IRArgNumber(value=0.5),
                IRArgNumber(value=1.25),
            )
        ),
    )


def test_a_kernel_initializer_reading_a_name_is_refused() -> None:
    source = CATEGORICAL_LOGITS_MORPHISM.replace(
        "logits=[-2.0, 0.5, 1.25]", "logits=scores"
    )
    with pytest.raises(
        UnsupportedConstruct, match="`logits=scores` .* is not a literal"
    ):
        Lower().forward(parse(source))


@pytest.mark.parametrize(
    "target", ["webppl", "church", "gen", "turing", "bugs", "jags"]
)
def test_categorical_logits_are_refused_by_probability_only_targets(
    target: str,
) -> None:
    with pytest.raises(UnsupportedConstruct, match="probability parameterization"):
        transpile(parse(CATEGORICAL_LOGITS), target=target)


def test_a_grouped_marginalization_states_its_index_map_on_the_observation() -> None:
    ir = Lower().forward(parse(GROUPED))
    probs, marginal, _ = ir.body
    assert isinstance(probs, IRSample)
    assert probs.args == (
        IRArgBroadcast(value=probs.args[0].value, target_shape=(4,)),  # type: ignore[union-attr]
    )
    assert isinstance(marginal, IRMarginalize)
    assert marginal.latent == "z"
    assert marginal.plate.batch_dims == (DimStatic(size=8, name="Item"),)
    # The latent's atoms are the elements of its index object `Comp`.
    assert marginal.constraint == CSIntegerInterval(lower=0, upper=3)
    (observe,) = marginal.scope
    assert isinstance(observe, IRObserve)
    assert observe.via == "idx"
    index_map = next(item for item in ir.inputs if item.name == "idx")
    assert index_map.constraint == CSIntegerInterval(lower=0, upper=7)


def test_a_gate_marginalizes_one_atom_pair_per_element() -> None:
    ir = Lower().forward(parse(GATED))
    marginal = next(node for node in ir.body if isinstance(node, IRMarginalize))
    assert marginal.family == "Bernoulli"
    assert marginal.plate.batch_dims == (DimStatic(size=6, name="Resp"),)
    gated, observe = marginal.scope
    assert isinstance(gated, IRDeterministic)
    assert gated.plate.batch_dims == (DimStatic(size=6, name="Resp"),)
    assert isinstance(observe, IRObserve)
    assert observe.via is None


def test_a_kernel_morphism_binds_its_heads_before_the_draw() -> None:
    ir = Lower().forward(parse(KERNEL))
    assert _kinds(ir.body) == [
        "IRDeterministic",
        "IRDeterministic",
        "IRDeterministic",
        "IRSample",
        "IRReturn",
    ]
    location, raw, scale, draw, _ = ir.body
    assert isinstance(location, IRDeterministic)
    assert location.name == "x_loc"
    assert isinstance(location.expr, LetExprAffineMap)
    assert location.expr.transform == "identity"
    assert isinstance(raw, IRDeterministic) and raw.name == "x_scale_raw"
    assert isinstance(scale, IRDeterministic) and scale.name == "x_scale"
    assert isinstance(draw, IRSample)
    assert draw.args == (
        IRArgRef(name="x_loc", indices=()),
        IRArgRef(name="x_scale", indices=()),
    )
    names = [item.name for item in ir.inputs]
    assert names == ["obs", "kernel_param_weight", "kernel_param_bias"]
    weight = ir.inputs[1]
    assert [
        dim.size for dim in weight.plate.batch_dims if isinstance(dim, DimStatic)
    ] == [4, 2]


def test_an_unknown_let_call_is_refused_under_its_kind() -> None:
    source = parse(REGRESSION.replace("alpha + beta * x", "helper(alpha)"))
    plan = Lower().forward(source, optimize=False)
    checked = type(plan).model_validate_json(plan.model_dump_json()).checked_module()
    assert not checked.entries
    assert checked.gap.startswith("let:call:unknown:helper;")
    with pytest.raises(UnsupportedConstruct) as caught:
        transpile(source, target="stan")
    assert caught.value.kinds == ["let:call:unknown:helper"]


def test_a_program_template_draw_is_planned_in_place() -> None:
    """A draw from a program template plans the template's steps in the
    caller: its draw of ``z`` is the site ``theta$z``, spelled
    ``theta____z``, under a plate of the object the draw names, and its
    return binds ``theta``."""
    source = """\
object School : FinSet 3
object Effect : Real 1
program effects[K : FinSet](spread : Real) : K -> Effect
    let z : K <- sample Normal(loc=0.0, scale=1.0)
    let effect = spread * z
    return effect
program prog : School -> Effect
    let theta <- program effects[School](0.5)
    return theta
export prog
"""
    ir = Lower().forward(parse(source))
    names = [getattr(node, "name", None) for node in ir.body]
    samples = [node for node in ir.body if isinstance(node, IRSample)]
    assert [sample.name for sample in samples] == ["theta____z"]
    assert names.index("theta____z") < names.index("theta")
    sample = samples[0]
    assert sample.family == "Normal"
    assert [dim.name for dim in sample.plate.batch_dims] == ["School"]


def test_gallery_scalars_follow_runtime_positions_after_static_binders(
    tmp_path: Path,
) -> None:
    """Static extents and nested tensor types must not shift a scalar's value."""
    source = """\
index Flag = Seen | Unseen
family Tagged[
    # Uniform family parameters are static.
    A : Type,
](
    # Refinable family indices are static too.
    tag : Flag,
) : Type
    constructor Present : A -> Tagged[A](Seen)
define identity[
    # Computation specialization.
    A : Type,
](
    # Computation runtime value.
    value : A,
) : A !{} =
    return value
object Out : Real 1
program model[
    # Program specialization.
    n : Nat,
](
    # The extent is static; these are runtime inputs.
    x : Real[Fin n, Fin 2],

    # These scalars follow a tensor whose type contains a comma.
    count : Nat,
    scale : Real,
) : n -> Out
    let b <- sample Normal(loc=0.0, scale=scale)
    return b
export model
"""
    path = tmp_path / "model.qvr"
    path.write_text(source)
    declared = _exported_value_parameters(path)
    assert tuple(name for name, _ in declared["model"]) == ("x", "count", "scale")
    for call in (
        "fit = program.model([[1.0, 2.0]], 2, 0.5)",
        "fit = program.model(count=2, scale=0.5)",
    ):
        bound = _scalar_program_arguments(call, path, declared)
        assert bound == {"count": 2, "scale": 0.5}
        assert isinstance(bound["count"], int)
    with pytest.raises(RuntimeError, match="nonnegative integer"):
        _scalar_program_arguments(
            "fit=program.model(count=2.5, scale=0.5)", path, declared
        )


CALLS = """\
object Obs : FinSet 4

define shift(x : Real, k : Real) : Real !{} =
    return x + k

define noisy(x : Real) : Real !{random} =
    let y <- perform random.sample[Real](site("noise"), Normal(loc=x, scale=0.1))
    return y

instance random : Random

object Values : Real 1

program prog : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let b <- shift(a, 2.0)
    let c <- noisy(b)
    observe y : Obs <- Normal(loc=c, scale=0.5)
    return c
export prog
"""


def test_a_pure_call_is_inlined_and_an_effectful_call_is_a_call() -> None:
    ir = Lower().forward(parse(CALLS))
    assert _kinds(ir.body) == [
        "IRSample",
        "IRDeterministic",
        "IRCall",
        "IRObserve",
        "IRReturn",
    ]
    _, shifted, call, observe, _ = ir.body
    assert isinstance(shifted, IRDeterministic)
    assert shifted.name == "b"
    assert isinstance(shifted.expr, LetExprBinOp)
    assert shifted.expr.op == "+"
    assert isinstance(call, IRCall)
    assert call.name == "c"
    assert call.callee == "noisy"
    assert call.static_arguments == ()
    assert call.arguments == (LetExprVar(name="b"),)
    assert call.random_instance.text.startswith("qiec:effect-instance:")
    assert call.score_instance.text.startswith("qiec:effect-instance:")
    assert call.plate.batch_dims == ()
    assert isinstance(observe, IRObserve)
    assert observe.args[0] == IRArgRef(name="c", indices=())


def test_an_index_map_is_bounded_by_the_groups_not_the_rows() -> None:
    # Twelve observation rows map into eight groups: the map's values run
    # over the groups, so its range is 0..7, not 0..11.
    source = GROUPED.replace(
        "object Comp : FinSet 4\n", "object Comp : FinSet 4\nobject Resp : FinSet 12\n"
    ).replace("observe r : Item <-", "observe r : Resp <-")
    ir = Lower().forward(parse(source))
    index_map = next(item for item in ir.inputs if item.name == "idx")
    assert index_map.constraint == CSIntegerInterval(lower=0, upper=7)
    assert index_map.plate.batch_dims == (DimStatic(size=12, name="Resp"),)
