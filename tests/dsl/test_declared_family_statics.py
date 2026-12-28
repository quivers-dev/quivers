"""Sizes a draw writes for the static binders of a declared distribution.

``Placed[3](rate)`` binds the telescope of ``Placed`` as ``f[3](x)`` binds a
computation's: the density, the sampler and every other member run at the
written sizes. A binder a parameter's or value's shape gives may be written
too, and then the two must agree; one that no shape gives must be written.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from quivers.continuous.declared_checks import check_declared_family
from quivers.dsl import loads as compile_source
from quivers.dsl import lower_flat_to_qiec, parse
from quivers.dsl.compiler.core import CompileError
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.inference.prior import PriorDraws
from quivers.qiec import KernelError, QiecModule
from quivers.qiec.canonical import sampleable_type
from quivers.qiec.checking import infer_value
from quivers.qiec.content_hash import _fields
from quivers.qiec.distributions import seed_reference_rng
from quivers.qiec.identifiers import StaticVariableId
from quivers.qiec.kinds import NAT
from quivers.qiec.module import validate_module
from quivers.qiec.program_runtime import run_program, sample_program
from quivers.qiec.serialization import JsonValue, dumps, loads
from quivers.qiec.terms import DistributionValue, LiteralValue
from quivers.qiec.types import INT, REAL, IndexLiteral, IndexTerm, IndexVariable
from quivers.transpile import UnsupportedConstruct, transpile

PLACED = """instance random : Random

object Trial : FinSet 1
object ResponseCode : Int
object Row : FinSet 4
object Place : FinSet 3
object Many : FinSet 2000

define entry(loc : Real, scale : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("e"), Normal(loc=loc, scale=scale))
    return e

distribution Placed[m : Nat](rate : Real) [rate=positive, support=nonnegative_integer] : Int
    define log_density(y : Int) : Real !{} =
        let total = sum(for q : Fin m. exp(0.0 - rate * real(int(q))))
        return log(sum(for q : Fin m. select(int(q) == y, exp(0.0 - rate * real(int(q))) / total, 0.0)))
    define sample() : Int !{random} =
        let place <- perform random.sample[Int](site("place"), Categorical(logits=for q : Fin m. 0.0 - rate * real(int(q))))
        return place

distribution Sized[n : Nat, m : Nat](loc : Real[Fin n]) : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        return 0.0 - real(m) * sum((y - loc) * (y - loc)) + 0.5 * real(n) * log(real(m) / 3.141592653589793)
    define sample() : Real[Fin n] !{random} =
        let e <- traverse(loc, x -> entry(x, pow(2.0 * real(m), 0.0 - 0.5)))
        return e

"""


def _lower(source: str) -> QiecModule:
    """Lower and check a module."""
    return lower_flat_to_qiec(
        interpret_source(source), module_name="sized", file_path="sized.qvr"
    )


def _mass(place: int, rate: float, places: int) -> float:
    """The log mass of a place, written out."""
    total = sum(math.exp(-rate * q) for q in range(places))
    return -rate * place - math.log(total)


OBSERVED = """program seen(y : Int[Fin Row]) : Row -> ResponseCode
    let rate <- sample HalfNormal(scale=1.0)
    observe y : Row <- Placed[3](rate=rate)
    return y
"""


def _prior(rate: float) -> float:
    """The half-normal log density at a rate."""
    return math.log(2.0) - 0.5 * math.log(2.0 * math.pi) - 0.5 * rate * rate


def test_an_observation_binds_the_written_size() -> None:
    """The density sums over the written number of places, on both runtimes."""
    data = {"y": [0, 1, 2, 1]}
    expected = _prior(0.5) + sum(_mass(place, 0.5, 3) for place in data["y"])
    run = run_program(_lower(PLACED + OBSERVED), "seen", data=data, sites={"rate": 0.5})
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    rate = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    trace = Model(PLACED + OBSERVED, entry="seen").bind(data).trace({"rate": rate})
    assert trace.log_joint is not None
    joint = trace.log_joint.sum()
    assert float(joint.detach()) == pytest.approx(expected, rel=1e-12)
    joint.backward()
    step = 1e-6
    slope = sum(
        (_mass(y, 0.5 + step, 3) - _mass(y, 0.5 - step, 3)) / (2 * step)
        for y in data["y"]
    )
    assert rate.grad is not None
    assert float(rate.grad) == pytest.approx(slope - 0.5, rel=1e-6)


@pytest.mark.parametrize("places", [2, 5])
def test_a_sampler_draws_at_the_written_size(places: int) -> None:
    """Draws cover the written places with the written law's frequencies."""
    source = f"""{PLACED}program drawn() : Many -> ResponseCode
    let y : Many <- sample Placed[{places}](rate=0.3)
    return y
"""
    seed_reference_rng(1)
    values = torch.as_tensor(sample_program(_lower(source), "drawn", data={}).value)
    prior = Model(source, entry="drawn").bind({}).prior_draws(num_samples=1, seed=2)
    assert isinstance(prior, PriorDraws)
    for drawn in (values, prior.samples["y"]):
        counts = torch.bincount(drawn.reshape(-1).long(), minlength=places)
        assert counts.numel() == places
        for place in range(places):
            share = math.exp(_mass(place, 0.3, places))
            spread = 5.0 * math.sqrt(share * (1.0 - share) / 2000)
            assert float(counts[place]) / 2000 == pytest.approx(share, abs=spread)


def test_a_marginalized_latent_is_drawn_at_the_written_size() -> None:
    """A block over a family without finite support draws at the written size."""
    source = f"""{PLACED}program summed(y : Real) : Trial -> Real 1
    marginalize z <- Placed[3](rate=0.7)
        observe y <- Normal(loc=real(z), scale=1.0)
    return y
"""
    run = run_program(_lower(source), "summed", data={"y": 1.4}, sites={"z": 2})
    expected = _mass(2, 0.7, 3) - 0.5 * (1.4 - 2.0) ** 2 - 0.5 * math.log(2.0 * math.pi)
    assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    trace = Model(source, entry="summed").bind({"y": 1.4}).trace({"z": torch.tensor(2)})
    assert trace.log_joint is not None
    assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_a_size_may_be_the_programs_own_binder() -> None:
    """A generic program passes its binder on, at each size it is run at."""
    source = f"""{PLACED}program generic[k : Nat](y : Int) : Trial -> ResponseCode
    observe y <- Placed[k](rate=0.5)
    return y

program two(y : Int) : Trial -> ResponseCode
    let a <- program generic[2](y)
    return y

program four(y : Int) : Trial -> ResponseCode
    let a <- program generic[2 + 2](y)
    return y
"""
    module = _lower(source)
    for entry, places in (("two", 2), ("four", 4)):
        expected = _mass(1, 0.5, places)
        run = run_program(module, entry, data={"y": 1}, sites={})
        assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
        trace = Model(source, entry=entry).bind({"y": 1}).trace({})
        assert trace.log_joint is not None
        assert float(trace.log_joint.sum()) == pytest.approx(expected, rel=1e-6)


def test_a_generic_program_runs_as_an_entry_at_a_given_size() -> None:
    """The size stays the program's binder until the entry is instantiated."""
    module = _lower(
        f"""{PLACED}program generic[k : Nat](y : Int) : Trial -> ResponseCode
    observe y <- Placed[k + 1](rate=0.5)
    return y
"""
    )
    for size in (1, 3):
        run = run_program(
            module,
            "generic",
            data={"y": 1},
            sites={},
            static_arguments=(IndexLiteral(value=size, sort=NAT),),
        )
        assert float(run.log_joint) == pytest.approx(_mass(1, 0.5, size + 1), rel=1e-12)


SIZED = """program vector(y : Real[Fin Place]) : Place -> Real 1
    observe y <- Sized[{sizes}](loc=[0.5, 1.0, 1.5])
    return y
"""


def test_a_size_a_shape_gives_may_be_written_and_must_agree() -> None:
    """The written size of ``loc`` is checked against its three entries."""
    module = _lower(PLACED + SIZED.format(sizes="3, 2"))
    run = run_program(module, "vector", data={"y": [0.0, 1.0, 2.0]}, sites={})
    assert float(run.log_joint) == pytest.approx(
        -2.0 * 0.5 + 1.5 * math.log(2.0 / math.pi), rel=1e-12
    )
    with pytest.raises((QiecDiagnosticError, KernelError)) as raised:
        _lower(PLACED + SIZED.format(sizes="4, 2"))
    message = str(raised.value)
    assert "static argument 'n' is written as 4" in message
    assert "parameter 'loc' gives it the size 3" in message


@pytest.mark.parametrize(
    ("draw", "fragment"),
    [
        ("Placed(rate=0.5)", "no shape fixes 'm'; write the static arguments [m]"),
        ("Placed[3, 4](rate=0.5)", "binds [m]; 2 static argument(s) are written"),
        ("Poisson[3](rate=0.5)", "'Poisson' is neither a program template nor"),
        ("Placed[Real](rate=0.5)", "Real"),
    ],
    ids=["omitted", "too-many", "no-binders", "not-a-size"],
)
def test_sizes_that_do_not_fit_the_telescope_are_refused(
    draw: str, fragment: str
) -> None:
    """Each binder takes one size, and only binders take sizes."""
    source = f"""{PLACED}program seen(y : Int) : Trial -> ResponseCode
    observe y <- {draw}
    return y
"""
    with pytest.raises((QiecDiagnosticError, KernelError, CompileError)) as raised:
        _lower(source)
    assert fragment in str(raised.value)


INFERRED = """program seen(y : Real[Fin Place]) : Place -> Real 1
    observe y <- Plain(loc=[0.5, 1.0, 1.5])
    return y

distribution Plain[n : Nat](loc : Real[Fin n]) : Real[Fin n]
    define log_density(y : Real[Fin n]) : Real !{} =
        return 0.0 - sum((y - loc) * (y - loc))
"""


def _law_fields(text: str) -> set[bool]:
    """Whether each construction of a declared law on the wire holds sizes.

    Parameters
    ----------
    text : str
        A serialized module.

    Returns
    -------
    set[bool]
        One entry per answer among the constructions.
    """
    found: set[bool] = set()
    stack: list[JsonValue] = [json.loads(text)]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
            fields = node.get("fields")
            if isinstance(fields, list):
                named = {
                    item["name"]: item["value"]
                    for item in fields
                    if isinstance(item, dict) and "name" in item and "value" in item
                }
                if named.get("tag") == "distribution" and named.get("name") in (
                    "Placed",
                    "Plain",
                ):
                    found.add("static_arguments" in named)
    return found


def test_written_sizes_cross_the_wire_and_inferred_ones_leave_no_field() -> None:
    """The wire records sizes only where the source writes them."""
    written = _lower(PLACED + OBSERVED)
    text = dumps(written)
    assert _law_fields(text) == {True}
    inferred = _lower(PLACED + INFERRED)
    assert _law_fields(dumps(inferred)) == {False}
    restored = loads(text)
    assert isinstance(restored, QiecModule)
    assert restored == written
    data = {"y": [0, 1, 2, 1]}
    first = run_program(written, "seen", data=data, sites={"rate": 0.5}).log_joint
    second = run_program(restored, "seen", data=data, sites={"rate": 0.5}).log_joint
    assert float(first) == float(second)


_COUPLED = """object Trial : FinSet 1
object ResponseCode : Int

distribution Paired[n : Nat, m : Nat](a : Real[Fin (n + m)], b : Real[Fin (n + m + m)]) : Real
    define log_density(y : Real) : Real !{{}} =
        return y * (sum(for i : Fin n. 1.0) + 10.0 * sum(for j : Fin m. 1.0))

program seen(a : Real[Fin {first}], b : Real[Fin {second}], y : Real) : Trial -> Real 1
    observe y <- Paired(a=a, b=b)
    return y

export seen
"""


@pytest.mark.parametrize(
    ("first", "second", "sizes"), [(5, 8, (2, 3)), (5, 7, (3, 2)), (4, 4, (4, 0))]
)
def test_sizes_that_two_shapes_fix_together_are_not_written(
    first: int, second: int, sizes: tuple[int, int]
) -> None:
    """Neither argument gives a binder its size alone, and the two do.

    Parameters
    ----------
    first : int
        The first argument's length, ``n + m``.
    second : int
        The second argument's length, ``n + 2 m``.
    sizes : tuple[int, int]
        The binders' only sizes at those lengths.
    """
    source = _COUPLED.format(first=first, second=second)
    a, b, expected = [0.0] * first, [0.0] * second, 2.0 * (sizes[0] + 10.0 * sizes[1])
    run = run_program(_lower(source), "seen", data={"a": a, "b": b, "y": 2.0}, sites={})
    assert float(run.log_joint) == expected
    data = {"a": torch.tensor(a), "b": torch.tensor(b), "y": torch.tensor([2.0])}
    program = compile_source(source).morphism
    assert float(program.log_joint(torch.zeros(1, 1), data)) == expected


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        (5, 4, "extent 'm' has no nonnegative integer solution"),
        (5, 12, "extent 'n' has no nonnegative integer solution"),
    ],
)
def test_lengths_no_sizes_give_are_refused(
    first: int, second: int, reason: str
) -> None:
    """The refusal names the binder whose only size would be negative.

    Parameters
    ----------
    first : int
        The first argument's length.
    second : int
        The second argument's length.
    reason : str
        What the refusal says of the binder.
    """
    with pytest.raises(QiecDiagnosticError) as refused:
        _lower(_COUPLED.format(first=first, second=second))
    assert reason in str(refused.value)


@pytest.mark.parametrize(
    ("length", "second", "reason"),
    [
        ("n + n + m", 8, "extent 'm' has no nonnegative integer solution"),
        ("n + n + m + m", 10, "no shape fixes 'n', 'm'; write the static arguments"),
    ],
    ids=["fractional", "underdetermined"],
)
def test_lengths_that_leave_a_size_open_or_fractional_are_refused(
    length: str, second: int, reason: str
) -> None:
    """Dependent lengths fix neither binder; others fix no whole one.

    Parameters
    ----------
    length : str
        The second argument's length in the declaration.
    second : int
        Its length at the draw, beside a first argument of length 5.
    reason : str
        What the refusal says of the binders.
    """
    first = "n + m + m" if length == "n + n + m" else "n + m"
    source = (
        _COUPLED.format(first=5, second=second)
        .replace("b : Real[Fin (n + m + m)]", f"b : Real[Fin ({length})]")
        .replace("a : Real[Fin (n + m)]", f"a : Real[Fin ({first})]")
    )
    with pytest.raises(QiecDiagnosticError) as refused:
        _lower(source)
    assert reason in str(refused.value)


def test_the_checks_run_at_given_sizes() -> None:
    """The consistency checks take the sizes no argument carries."""
    module = _lower(PLACED)
    for places in (2, 5):
        report = check_declared_family(
            module, "Placed", {"rate": 0.4}, static_arguments=(places,)
        )
        assert report.passed
    with pytest.raises(ValueError, match="no value fixes the extent 'm'"):
        check_declared_family(module, "Placed", {"rate": 0.4})


def test_a_target_refuses_a_law_at_written_sizes() -> None:
    """No target writes a declared density at a static argument."""
    start = PLACED.index("define entry")
    only = (
        PLACED[:start]
        + PLACED[
            PLACED.index("distribution Placed") : PLACED.index("distribution Sized")
        ]
    )
    with pytest.raises(UnsupportedConstruct) as raised:
        transpile(parse(only + OBSERVED), target="stan")
    assert "`Placed`: the family binds static extents" in str(raised.value)


def _construction(module: QiecModule, size: IndexTerm) -> DistributionValue:
    """A construction of ``Placed`` at one size, or at none for size zero."""
    contract = next(
        item.contract for item in module.declared_families if item.name == "Placed"
    )
    return DistributionValue(
        family=contract.id,
        name="Placed",
        arguments=(("rate", LiteralValue(value=0.5, type=REAL)),),
        result_type=sampleable_type(INT),
        origin=module.declared_families[0].origin,
        static_arguments=() if size == IndexLiteral(value=0, sort=NAT) else (size,),
    )


def test_a_size_a_case_branch_binds_does_not_escape_it() -> None:
    """The kernel refuses a written size naming a variable that is not in scope."""
    module = _lower(PLACED)
    registry = validate_module(module)
    three = _construction(module, IndexLiteral(value=3, sort=NAT))
    assert infer_value(three, registry) == sampleable_type(INT)
    hidden = IndexVariable(
        name="k", sort=NAT, identity=StaticVariableId.derive("sized", "branch", "k")
    )
    with pytest.raises(KernelError, match="'Placed' contains a static variable that"):
        infer_value(_construction(module, hidden), registry)


def test_a_law_without_written_sizes_has_the_content_it_had() -> None:
    """Only a written size enters the content a definition is hashed by."""
    module = _lower(PLACED)
    named = {
        size: {
            name
            for name, _ in _fields(
                _construction(module, IndexLiteral(value=size, sort=NAT))
            )
        }
        for size in (0, 3)
    }
    assert named[3] - named[0] == {"static_arguments"}
