"""The precision of a number that has none of its own.

A literal beside a floating value takes that value's dtype. A literal with no
such value beside it, and an integer read as a real, is built at the working
precision of the run: the promotion of every value the run is given. Each
program is scored by the compiled plan and by the reference machine, and each
is compared with the same arithmetic written in torch, so that an error the two
evaluators share is an error here.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import HostDatum, MonadicProgram
from quivers.dsl import loads
from quivers.inference.trace import trace
from quivers.dsl.compiler import programs
from quivers.effects import joint_plan
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.qiec.loops import CompiledValue

type Given = dict[str, torch.Tensor]
type Number = Callable[[float], torch.Tensor]
type Closed = Callable[[Given, Number], torch.Tensor]
type Score = Callable[[MonadicProgram, torch.Tensor, Given], torch.Tensor]

_SOURCE = """object One : FinSet 1

define value(a : Int, x : Real, scale : Real, unread : Real, u : Real[Fin 3]) : Real !{{}} =
    {body}

program p(a : Int, x : Real, scale : Real, unread : Real, u : Real[Fin 3]) : One -> Int
    let v <- value(a, x, scale, unread, u)
    score s = v
    let point = 0
    return point

export p
"""

#: Bodies of `value`, each with the arithmetic it writes.
_BODIES: dict[str, tuple[str, Closed]] = {
    "literal": ("return 0.1", lambda v, k: k(0.1)),
    "literal beside a value": (
        "return 0.1 * x + scale",
        lambda v, k: 0.1 * v["x"] + v["scale"],
    ),
    "logarithm": (
        "let n = log(0.3)\n    return n + x",
        lambda v, k: torch.log(k(0.3)) + v["x"],
    ),
    "integer": ("return real(a) * 0.1", lambda v, k: k(float(v["a"])) * k(0.1)),
    "quotient": (
        "return real(a) / 3.0 + x",
        lambda v, k: k(float(v["a"])) / k(3.0) + v["x"],
    ),
    "wide integer": (
        "return real(a + 16777210) * x",
        lambda v, k: k(float(v["a"] + 16777210)) * v["x"],
    ),
    "list": (
        "return sum([0.1, 0.2] * x)",
        lambda v, k: torch.stack([k(0.1) * v["x"], k(0.2) * v["x"]]).sum(),
    ),
    "named list": (
        "let c = [0.1, 0.7]\n    return sum(c * x) + scale",
        lambda v, k: torch.stack([k(0.1) * v["x"], k(0.7) * v["x"]]).sum() + v["scale"],
    ),
    "comprehension": (
        "return sum(for i : Fin 3. u[i] * scale)",
        lambda v, k: torch.stack([entry * v["scale"] for entry in v["u"]]).sum(),
    ),
    "literal in a comprehension": (
        "return sum(for i : Fin 3. u[i] * 0.1)",
        lambda v, k: torch.stack([entry * 0.1 for entry in v["u"]]).sum(),
    ),
    "literals alone in a comprehension": (
        "return sum(for i : Fin 3. log(0.3) * 0.1)",
        lambda v, k: torch.stack([torch.log(k(0.3)) * k(0.1)] * 3).sum(),
    ),
    "literal factor of a term": (
        "return sum(for i : Fin 3. scale - 0.1 * u[i])",
        lambda v, k: torch.stack([v["scale"] - 0.1 * w for w in v["u"]]).sum(),
    ),
    "product of literals": (
        "return 0.5 * 0.3 * x",
        lambda v, k: k(0.5) * k(0.3) * v["x"],
    ),
    "product of literals in a comprehension": (
        "return sum(for i : Fin 3. 0.5 * 0.3 * u[i])",
        lambda v, k: torch.stack([k(0.5) * k(0.3) * w for w in v["u"]]).sum(),
    ),
    "negated literal in a comprehension": (
        "return sum(for i : Fin 3. -0.3 * u[i])",
        lambda v, k: torch.stack([-0.3 * w for w in v["u"]]).sum(),
    ),
    "literal beside a maximum": (
        "return sum(for i : Fin 3. max(u[i], 0.3) + scale)",
        lambda v, k: torch.stack(
            [torch.maximum(w.to(k(0.3)), k(0.3)) + v["scale"] for w in v["u"]]
        ).sum(),
    ),
    "index in a comprehension": (
        "return sum(for i : Fin 3. real(int(i)) * 0.1 + u[i])",
        lambda v, k: torch.stack(
            [k(float(i)) * k(0.1) + entry for i, entry in enumerate(v["u"])]
        ).sum(),
    ),
    "list in a comprehension": (
        "let c = [0.1, 0.2, 0.7]\n    return sum(for i : Fin 3. c[i] * u[i])",
        lambda v, k: torch.stack(
            [k(w) * entry for w, entry in zip((0.1, 0.2, 0.7), v["u"], strict=True)]
        ).sum(),
    ),
}

_EVALUATORS: dict[str, Score] = {
    "compiled": lambda program, x, given: program.log_joint(x, given),
    "machine": lambda program, x, given: REFERENCE_EVALUATOR.log_joint(
        program, x, given
    ),
}

_REALS = ("x", "scale", "unread", "u")


def _given(dtypes: dict[str, torch.dtype]) -> Given:
    """The values of a run.

    Parameters
    ----------
    dtypes : dict[str, torch.dtype]
        The dtype of each real input; one absent is ``float32``.

    Returns
    -------
    Given
        The values by name.
    """
    values = {"x": 0.3, "scale": 0.7, "unread": 1.9, "u": [0.2, 1.3, 0.9]}
    return {
        "a": torch.tensor(7),
        **{
            name: torch.tensor(value, dtype=dtypes.get(name, torch.float32))
            for name, value in values.items()
        },
    }


def _program(body: str) -> MonadicProgram:
    """The program whose only score is one body's value.

    Parameters
    ----------
    body : str
        The body of `value`.

    Returns
    -------
    MonadicProgram
        The program.
    """
    program = loads(_SOURCE.format(body=body)).morphism
    assert isinstance(program, MonadicProgram)
    return program


@pytest.mark.parametrize("evaluator", _EVALUATORS)
@pytest.mark.parametrize("name", _BODIES)
def test_a_number_is_built_at_the_promotion_of_every_given_value(
    name: str, evaluator: str
) -> None:
    body, closed = _BODIES[name]
    program = _program(body)
    for mix in itertools.product((torch.float32, torch.float64), repeat=4):
        given = _given(dict(zip(_REALS, mix, strict=True)))
        working = torch.float64 if torch.float64 in mix else torch.float32
        expected = closed(given, lambda value: torch.tensor(value, dtype=working))
        actual = _EVALUATORS[evaluator](program, torch.zeros(1, 1), given)
        assert actual.dtype == torch.promote_types(expected.dtype, torch.float32), mix
        assert torch.equal(actual[0], expected), mix


#: Expressions of a value ``E`` and an integer ``a``, each with whether every
#: number in it stands beside that value, so that the result has its dtype.
_LITERAL_FORMS: dict[str, bool] = {
    "-0.3 * E": True,
    "E * (-0.3)": True,
    "E + 0.1 - 0.3": True,
    "E / 3.0": True,
    "0.1 - E": True,
    "(0.5 * 0.3) * E": False,
    "0.5 * 0.3 * E": False,
    "(-(0.5 * 0.3)) * E": False,
    "(0.1 + 0.2) / 0.3 * E": False,
    "E * (1.0 - 0.3)": False,
    "2 * E": False,
    "c * E": False,
    "max(0.1, 0.3) * E": False,
    "(0.5 * real(a)) * E": False,
    "max(E, 0.1) - real(a) * 0.3": False,
}


@pytest.mark.parametrize("form", _LITERAL_FORMS)
def test_a_literal_has_one_precision_in_and_out_of_a_comprehension(form: str) -> None:
    named = "let c = 0.3\n    " if "c * E" in form else ""
    outside = _program(f"{named}return {form.replace('E', 'x')}")
    inside = _program(
        f"{named}let entries = for i : Fin 3. {form.replace('E', 'u[i]')}\n"
        "    return entries[1]"
    )
    for x, unread in itertools.product((torch.float32, torch.float64), repeat=2):
        given = _given({"x": x, "u": x, "unread": unread})
        given["u"] = given["u"].index_fill(0, torch.tensor(1), given["x"])
        own = x if _LITERAL_FORMS[form] else torch.promote_types(x, unread)
        for score in _EVALUATORS.values():
            alone = score(outside, torch.zeros(1, 1), given)
            entry = score(inside, torch.zeros(1, 1), given)
            assert (alone.dtype, entry.dtype) == (own, own), (x, unread)
            assert torch.equal(alone, entry), (x, unread)


_LAWS: dict[str, tuple[str, Closed]] = {
    "Normal": (
        "Normal(loc=0.1, scale=0.7), x",
        lambda v, k: (
            -((v["x"] - k(0.1)) ** 2) / (2 * k(0.7) ** 2)
            - torch.log(k(0.7))
            - 0.5 * math.log(2 * math.pi)
        ),
    ),
    "Categorical": (
        "Categorical(logits=[x, 0.1, 0.0]), 1",
        lambda v, k: torch.log_softmax(
            torch.stack([v["x"].to(k(0.0)), k(0.1), k(0.0)]), 0
        )[1],
    ),
}


@pytest.mark.parametrize("evaluator", _EVALUATORS)
@pytest.mark.parametrize("law", _LAWS)
def test_a_density_with_a_literal_parameter_has_the_working_precision(
    law: str, evaluator: str
) -> None:
    call, closed = _LAWS[law]
    program = _program(f"return weight_value(log_prob({call}))")
    for mix in itertools.product((torch.float32, torch.float64), repeat=2):
        given = _given(dict(zip(("x", "unread"), mix, strict=True)))
        working = torch.float64 if torch.float64 in mix else torch.float32
        expected = closed(given, lambda value: torch.tensor(value, dtype=working))
        actual = _EVALUATORS[evaluator](program, torch.zeros(1, 1), given)
        torch.testing.assert_close(actual[0], expected)


_ROLES = """object One : FinSet 1
object Line : Real 1

program p(datum : Real) : One -> Line
    let drawn <- sample Normal(loc=0.0, scale=1.0)
    observe seen <- Normal(loc=0.0, scale=1.0)
    let tenth = exp(log(0.1))
    score s = tenth
    return drawn

export p
"""


@pytest.mark.parametrize("evaluator", _EVALUATORS)
@pytest.mark.parametrize("wide", ["input", "datum", "drawn", "seen", None])
def test_each_value_given_to_a_run_sets_its_precision(
    wide: str | None, evaluator: str
) -> None:
    program = loads(_ROLES).morphism
    assert isinstance(program, MonadicProgram)

    def dtype(name: str) -> torch.dtype:
        return torch.float64 if name == wide else torch.float32

    zero = {name: torch.zeros(1, dtype=dtype(name)) for name in ("drawn", "seen")}
    given = {**zero, "datum": torch.tensor(1.0, dtype=dtype("datum"))}
    score = _EVALUATORS[evaluator]
    actual = score(program, torch.zeros(1, 1, dtype=dtype("input")), given)
    working = torch.float32 if wide is None else torch.float64
    tenth = torch.exp(torch.log(torch.tensor(0.1, dtype=working)))
    # A draw's own literal parameters have the precision of its input and
    # its value.
    densities = [
        Normal(torch.zeros((), dtype=own), torch.ones((), dtype=own)).log_prob(
            torch.zeros((), dtype=own)
        )
        for own in (
            torch.promote_types(dtype("input"), dtype(name))
            for name in ("drawn", "seen")
        )
    ]
    torch.testing.assert_close(
        actual[0],
        tenth + densities[0] + densities[1],
        rtol=4e-7 if wide is None else 1e-14,
        atol=0.0,
    )


def test_the_precision_is_read_once_for_a_compiled_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = _program("return real(a) * 0.1 + x")
    reads: list[torch.dtype] = []
    read = joint_plan.signature_precision

    def counted(
        signature: joint_plan.JointSignature, weights: frozenset[str]
    ) -> torch.dtype:
        reads.append(read(signature, weights))
        return reads[-1]

    monkeypatch.setattr(joint_plan, "signature_precision", counted)
    for _ in range(4):
        program.log_joint(torch.zeros(1, 1), _given({}))
    assert reads == [torch.float32]
    program.log_joint(torch.zeros(1, 1), _given({"unread": torch.float64}))
    assert reads == [torch.float32, torch.float64]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_value_called_outside_a_run_has_the_precision_of_its_arguments(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiled: list[CompiledValue] = []
    read = programs._compiled_value

    def kept(text: str) -> CompiledValue:
        compiled.append(read(text))
        return compiled[-1]

    monkeypatch.setattr(programs, "_compiled_value", kept)
    _program("return sum(for i : Fin 3. u[i] * 0.1 + log(0.3))")
    (value,) = compiled
    entries = _given({"u": dtype})["u"]
    actual = value.run(entries)
    assert isinstance(actual, torch.Tensor)
    tenth = torch.tensor(0.1, dtype=dtype)
    term = torch.log(torch.tensor(0.3, dtype=dtype))
    expected = torch.stack([entry * tenth + term for entry in entries])
    assert actual.dtype == dtype
    torch.testing.assert_close(
        actual, expected.sum() if actual.dim() == 0 else expected
    )


_RECORDS = """object One : FinSet 1

record Pair {{x : Real, w : Real}}

record Outer {{inner : Pair}}

program p(c : {type}) : One -> Int
    score s = {score}
    let point = 0
    return point

export p
"""

_single, _double = (
    {"x": torch.tensor(0.7, dtype=dtype), "w": torch.tensor(0.1, dtype=dtype)}
    for dtype in (torch.float32, torch.float64)
)


@pytest.mark.parametrize(
    ("type_", "score", "given", "read", "dtype"),
    [
        ("Pair", "c.x * log(0.3)", {"x": 0.7, "w": 0.1}, torch.float32, torch.float32),
        ("Pair", "c.x * log(0.3)", {**_double, "x": 0.7}, torch.float64, torch.float64),
        ("Pair", "c.x * log(0.3)", _single, torch.float32, torch.float32),
        ("Pair", "c.x * log(0.3)", _double, torch.float64, torch.float64),
        ("Pair", "c.x * log(0.3)", {**_single, "w": 0.1}, torch.float32, torch.float32),
        (
            "Outer",
            "c.inner.x * log(0.3)",
            {"inner": _double},
            torch.float64,
            torch.float64,
        ),
        (
            "Outer",
            "c.inner.x * log(0.3)",
            {"inner": _single},
            torch.float32,
            torch.float32,
        ),
        (
            "Pair[Fin 2]",
            "c[1].x * log(0.3)",
            [_single, _double],
            torch.float64,
            torch.float64,
        ),
        (
            "Pair[Fin 2]",
            "c[1].x * log(0.3)",
            [_single, _single],
            torch.float32,
            torch.float32,
        ),
        (
            "Pair[Fin 2]",
            "c[1].x * log(0.3)",
            (_single, _double),
            torch.float64,
            torch.float64,
        ),
    ],
)
def test_the_numbers_inside_host_data_count_towards_the_precision(
    type_: str,
    score: str,
    given: HostDatum,
    read: torch.dtype,
    dtype: torch.dtype,
) -> None:
    """A field given as a Python number is read at the precision of the run."""
    program = loads(_RECORDS.format(type=type_, score=score)).morphism
    assert isinstance(program, MonadicProgram)
    entry = torch.tensor(0.7, dtype=read)
    expected = entry.to(dtype) * torch.log(torch.tensor(0.3, dtype=dtype))
    for _ in range(2):
        actual = program.log_joint(torch.zeros(1, 1), {"c": given})
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual, expected.expand(1), rtol=2 * torch.finfo(dtype).eps, atol=0.0
        )


_WEIGHTED = """object Resp : FinSet 3

program p(w : Real[Fin Resp]) : Resp -> Real 1
    let m = log(0.3){other}
    let sigma = 0.7
    observe y : Resp <- Normal(loc=m, scale=sigma) [weights=w]
    return y

export p
"""


@pytest.mark.parametrize(
    ("other", "dtype"),
    [("", torch.float32), (" + sum(w) * 0.0", torch.float64)],
    ids=["weight-only", "also-computed-with"],
)
def test_the_weights_of_an_observation_do_not_count_towards_the_precision(
    other: str, dtype: torch.dtype
) -> None:
    """A weight multiplies the density of a row and enters no law."""
    program = loads(_WEIGHTED.format(other=other)).morphism
    assert isinstance(program, MonadicProgram)
    y = torch.tensor([0.2, -0.4, 1.1])
    w = torch.tensor([0.5, 2.0, 0.1], dtype=torch.float64)
    x = torch.zeros(1, 1, dtype=torch.long)
    recorded = trace(program, x, {"y": y, "w": w})
    raw = recorded.sites["y"].sampleable.raw_log_prob_pointwise(
        recorded.sites["y"].value
    )
    assert raw.dtype == dtype
    score = (y.to(dtype) - torch.log(torch.tensor(0.3, dtype=dtype))) / 0.7
    expected = -0.5 * score.square() - math.log(0.7) - 0.5 * math.log(2 * math.pi)
    torch.testing.assert_close(
        raw.reshape(-1), expected, rtol=16 * torch.finfo(dtype).eps, atol=0.0
    )
    for _ in range(2):
        joint = program.log_joint(x, {"y": y, "w": w})
        assert joint.dtype == torch.float64
        torch.testing.assert_close(
            joint.sum(), (w * raw.reshape(-1)).sum(), rtol=1e-12, atol=0.0
        )
