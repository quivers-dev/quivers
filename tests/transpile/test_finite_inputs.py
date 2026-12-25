"""An element of a finite type enters an emitted program as its position.

The position is an integer from zero in the type's order, on every target.
`encode_inputs` writes it for each value a run of the program takes, and the
emitted program refuses an input that is not one: a number out of range, or
the tagged constructor value of the reference machine, would otherwise select
some element, the last of an array or the last case of an analysis. Pyro,
PyMC, JAGS and Church run on this machine; the other hosts run in their
containers in ``test_finite_inputs_numeric``.
"""

from __future__ import annotations

import math
import pathlib
import subprocess
from collections.abc import Callable
from typing import cast

import numpy as np
import pymc
import pyro
import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec.axes import element_at
from quivers.qiec.entries import HostValue
from quivers.qiec.evaluator import held_element
from quivers.qiec.host_values import HostValueError, typed_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.transpile import (
    UnsupportedConstruct,
    available_targets,
    encode_inputs,
    transpile,
)
from tests.transpile._offsets import owed_offset
from tests.transpile._tools import require_scheme, require_tool

DECLARATIONS = """\
object Shade : {red, green, blue}

object R : Real 1

family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

define weigh(c : Coin) : Real !{} =
    case c
        Heads =>
            return 1.0
        Tails =>
            return 2.0

"""

WEIGHTS = [1.0, 2.0, 4.0]


def program(parameter: str, step: str) -> str:
    """A program that observes one normal datum at a mean its input selects.

    Parameters
    ----------
    parameter : str
        The type of the input ``c``.
    step : str
        The step that binds the mean ``m`` from ``c`` and the weights ``w``.

    Returns
    -------
    str
        The source.
    """
    return (
        DECLARATIONS
        + f"program p(c : {parameter}, w : Real[Shade]) : R -> R\n"
        + f"    {step}\n"
        + "    observe y <- Normal(loc=m, scale=1.0)\n"
        + "    return y\n\nexport p\n"
    )


type Mean = Callable[[int], float]

SCALARS: dict[str, tuple[str, int, Mean]] = {
    "object": (program("Shade", "let m = w[c]"), 3, lambda at: WEIGHTS[at]),
    "family": (
        program("Coin", "let m <- weigh(c)"),
        2,
        lambda at: (1.0, 2.0)[at],
    ),
    "sum": (program("Shade + Bool", "let m = real(int(c))"), 5, float),
}
"""Programs over one position: the source, how many there are, and the mean."""

ROWS = program("(Shade)[Fin 2]", "let m = w[c[0]] + 10.0 * w[c[1]]")
PAIR = program("Shade * Coin", "let m = w[c[0]] + 10.0 * weigh_pair(c[1])").replace(
    "weigh_pair(c[1])", "real(int(c[1]))"
)


def expected(mean: float) -> float:
    """The joint log density of the datum zero at a mean.

    Parameters
    ----------
    mean : float
        The mean.

    Returns
    -------
    float
        The unit normal's log density.
    """
    return -0.5 * mean * mean - 0.5 * math.log(2.0 * math.pi)


def checked(source: str) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module, before any target reads it.
    """
    return cast(QiecModule, Compiler(parse(source)).qiec_module)


def pyro_joint(source: str, c: HostValue) -> float:
    """The emitted Pyro program's joint at the datum zero.

    Parameters
    ----------
    source : str
        The source.
    c : HostValue
        The input.

    Returns
    -------
    float
        The log density.
    """
    names: dict[str, Callable[..., torch.Tensor]] = {}
    exec(transpile(parse(source), target="pyro").decode(), names)  # noqa: S102
    trace = pyro.poutine.trace(names["model"]).get_trace(
        r=torch.zeros(1), c=c, w=torch.tensor(WEIGHTS), y=torch.tensor(0.0)
    )
    return float(trace.log_prob_sum())


def pymc_model(source: str, c: HostValue) -> pymc.Model:
    """The emitted PyMC program's model, at the datum zero.

    Parameters
    ----------
    source : str
        The source.
    c : HostValue
        The input.

    Returns
    -------
    pymc.Model
        The model.
    """
    names: dict[str, Callable[..., pymc.Model]] = {}
    exec(  # noqa: S102
        "import numpy as np\nimport pymc\n"
        + transpile(parse(source), target="pymc").decode(),
        names,
    )
    return names["build_model"](
        r=np.zeros(1), c=c, w=np.array(WEIGHTS), y=np.array(0.0)
    )


def pymc_joint(source: str, c: HostValue) -> float:
    """The emitted PyMC program's joint at the datum zero.

    Parameters
    ----------
    source : str
        The source.
    c : HostValue
        The input.

    Returns
    -------
    float
        The log density.
    """
    return float(pymc_model(source, c).compile_logp()({}))


def graph_joint(
    target: str, source: str, c: HostValue, scratch: pathlib.Path
) -> float | None:
    """The joint JAGS gives a JAGS or BUGS program at the datum zero.

    Parameters
    ----------
    target : str
        ``jags`` or ``bugs``.
    source : str
        The source.
    c : HostValue
        The input: a number, or a tuple of them.
    scratch : pathlib.Path
        An empty directory.

    Returns
    -------
    float | None
        The log density, or ``None`` where JAGS refuses the data.
    """
    (scratch / "model.bug").write_bytes(transpile(parse(source), target=target))
    held = f"c({', '.join(map(str, c))})" if isinstance(c, tuple) else str(c)
    (scratch / "data.R").write_text(
        f"c <- {held}\ny <- 0\nw <- c({', '.join(map(str, WEIGHTS))})\n"
    )
    (scratch / "run.cmd").write_text(
        'load dic\nmodel in "model.bug"\ndata in "data.R"\ncompile\ninitialize\n'
        'monitor deviance\nupdate 1\ncoda *, stem("draws")\nexit\n'
    )
    finished = subprocess.run(
        [require_tool("jags"), "run.cmd"],
        cwd=scratch,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = finished.stdout + finished.stderr
    if any(
        refusal in log
        for refusal in (
            "inconsistent with parents",
            "Invalid parent values",
            "out of range",
        )
    ):
        return None
    draws = scratch / "drawschain1.txt"
    assert draws.exists(), log
    return -0.5 * float(draws.read_text().split()[1].replace("Inf", "inf"))


def church_accepts(source: str, c: str, scratch: pathlib.Path) -> bool:
    """Whether the emitted Church program runs on an input.

    Parameters
    ----------
    source : str
        The source.
    c : str
        The input, as Scheme writes it.
    scratch : pathlib.Path
        A directory for the program.

    Returns
    -------
    bool
        False where the program raises its refusal of the input.
    """
    path = scratch / "model.scm"
    values = {
        "r": "'(0.0)",
        "c": c,
        "w": f"'({' '.join(map(str, WEIGHTS))})",
        "y": "0.0",
    }
    emitted = transpile(parse(source), target="church").decode()
    head = emitted[emitted.index("model", emitted.rindex("(define(model")) :]
    order = head[len("model") : head.index(")")].split()
    path.write_text(
        emitted + "\n(model " + " ".join(values[name] for name in order) + ")\n"
    )
    finished = subprocess.run(
        [require_scheme(), "--script", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if finished.returncode == 0:
        return True
    assert "not a position of its type" in finished.stdout + finished.stderr
    return False


@pytest.mark.parametrize("name", SCALARS)
def test_each_position_scores_as_its_element(name: str, tmp_path: pathlib.Path) -> None:
    source, size, mean = SCALARS[name]
    for at in range(size):
        wanted = expected(mean(at))
        assert pyro_joint(source, at) == pytest.approx(wanted, abs=1e-5)
        assert pymc_joint(source, at) == pytest.approx(wanted, abs=1e-6)
        for target in ("jags", "bugs"):
            owed = owed_offset(
                target, parse(source), transpile(parse(source), target=target)
            )
            assert owed == pytest.approx(-math.log(size) if target == "bugs" else 0.0)
            scratch = tmp_path / f"{target}-{at}"
            scratch.mkdir()
            found = graph_joint(target, source, at, scratch)
            assert found is not None
            assert found - owed == pytest.approx(wanted, abs=1e-4)
        assert church_accepts(source, str(at), tmp_path)


@pytest.mark.parametrize("name", SCALARS)
@pytest.mark.parametrize("outside", ["below", "above", "far above"])
def test_a_number_that_is_no_position_is_refused(
    name: str, outside: str, tmp_path: pathlib.Path
) -> None:
    source, size, _ = SCALARS[name]
    at = {"below": -1, "above": size, "far above": size + 4}[outside]
    with pytest.raises(ValueError, match="not a position of its type"):
        pyro_joint(source, at)
    with pytest.raises(ValueError, match="not a position of its type"):
        pymc_model(source, at)
    for target in ("jags", "bugs"):
        scratch = tmp_path / target
        scratch.mkdir()
        assert graph_joint(target, source, at, scratch) in (None, -math.inf)
    assert not church_accepts(source, str(at), tmp_path)


def test_a_fraction_is_no_position(tmp_path: pathlib.Path) -> None:
    source, _, _ = SCALARS["family"]
    with pytest.raises(ValueError, match="not a position of its type"):
        pyro_joint(source, 0.5)
    with pytest.raises(ValueError, match="not a position of its type"):
        pymc_model(source, 0.5)
    assert graph_joint("jags", source, 0.5, tmp_path) in (None, -math.inf)
    assert not church_accepts(source, "0.5", tmp_path)


def test_a_constructor_value_is_no_position(tmp_path: pathlib.Path) -> None:
    """The tagged form compares unequal to every position but the last."""
    source, _, _ = SCALARS["family"]
    tagged = {"constructor": "qiec:constructor:0", "fields": ()}
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        pyro_joint(source, tagged)
    with pytest.raises((TypeError, ValueError)):
        pymc_model(source, tagged)
    assert not church_accepts(source, '\'(("constructor" . "Heads"))', tmp_path)


def test_every_entry_of_an_array_is_checked(tmp_path: pathlib.Path) -> None:
    wanted = expected(WEIGHTS[2] + 10.0 * WEIGHTS[0])
    assert pyro_joint(ROWS, torch.tensor([2, 0])) == pytest.approx(wanted, abs=1e-3)
    assert pymc_joint(ROWS, np.array([2, 0])) == pytest.approx(wanted, abs=1e-6)
    assert church_accepts(ROWS, "'(2 0)", tmp_path)
    for position, target in enumerate(("jags", "bugs")):
        scratch = tmp_path / target
        scratch.mkdir()
        found = graph_joint(target, ROWS, (2, 0), scratch)
        assert found is not None
        owed = -2.0 * math.log(3.0) * position
        assert found - owed == pytest.approx(wanted, abs=1e-3)
        scratch = tmp_path / f"{target}-outside"
        scratch.mkdir()
        assert graph_joint(target, ROWS, (2, 3), scratch) in (None, -math.inf)
    with pytest.raises(ValueError, match="not a position of its type"):
        pyro_joint(ROWS, torch.tensor([2, -1]))
    with pytest.raises(ValueError, match="not a position of its type"):
        pymc_model(ROWS, np.array([0, 3]))
    assert not church_accepts(ROWS, "'(2 -1)", tmp_path)


def test_each_component_of_a_product_is_checked(tmp_path: pathlib.Path) -> None:
    wanted = expected(WEIGHTS[2] + 10.0)
    assert pyro_joint(PAIR, (2, 1)) == pytest.approx(wanted, abs=1e-3)
    assert pymc_joint(PAIR, (2, 1)) == pytest.approx(wanted, abs=1e-6)
    assert church_accepts(PAIR, "'(2 1)", tmp_path)
    for pair in ((3, 1), (2, 2), (-1, 0)):
        with pytest.raises(ValueError, match="not a position of its type"):
            pyro_joint(PAIR, pair)
        with pytest.raises(ValueError, match="not a position of its type"):
            pymc_model(PAIR, pair)
        assert not church_accepts(PAIR, f"'({pair[0]} {pair[1]})", tmp_path)


def test_a_symbolic_pymc_input_is_checked_where_the_model_is_evaluated() -> None:
    source, _, _ = SCALARS["object"]
    names: dict[str, Callable[..., pymc.Model]] = {}
    exec(  # noqa: S102
        "import numpy as np\nimport pymc\n"
        + transpile(parse(source), target="pymc").decode(),
        names,
    )
    with pymc.Model():
        c = pymc.Data("c", np.int32(1))
        model = names["build_model"](
            r=np.zeros(1), c=c, w=np.array(WEIGHTS), y=np.array(0.0)
        )
    joint = model.compile_logp()
    assert float(joint({})) == pytest.approx(expected(WEIGHTS[1]), abs=1e-6)
    c.set_value(np.asarray(-1, dtype=c.dtype))
    assert float(joint({})) == -math.inf
    c.set_value(np.asarray(3, dtype=c.dtype))
    assert float(joint({})) == -math.inf
    c.set_value(np.asarray(2, dtype=c.dtype))
    assert float(joint({})) == pytest.approx(expected(WEIGHTS[2]), abs=1e-6)


def test_stan_declares_the_range_with_the_input() -> None:
    for name, (source, size, _) in SCALARS.items():
        emitted = "".join(transpile(parse(source), target="stan").decode().split())
        assert f"int<lower=0,upper={size - 1}>c;" in emitted, name
    emitted = "".join(transpile(parse(ROWS), target="stan").decode().split())
    assert "array[2]int<lower=0,upper=2>c;" in emitted


@pytest.mark.parametrize("target", ["bugs", "jags", "stan"])
def test_a_product_input_is_refused_where_inputs_have_one_carrier(target: str) -> None:
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(parse(PAIR), target=target)
    (kind,) = refused.value.kinds
    assert kind.startswith("data:product-parameter:c: ")
    assert "one parameter for each component" in kind


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_an_array_of_products_is_refused(target: str) -> None:
    source = program("(Shade * Coin)[Fin 2]", "let q = c[0]\n    let m = w[q[0]]")
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(parse(source), target=target)
    assert refused.value.kinds


ENCODED: dict[str, int] = {
    "Shade": 3,
    "Coin": 2,
    "Shade + Bool": 5,
    "Shade + Coin": 5,
    "Fin 4": 4,
}


@pytest.mark.parametrize("spelled", ENCODED)
def test_the_encoder_inverts_the_reading_of_a_position(spelled: str) -> None:
    module = checked(program(spelled, "let m = 1.0"))
    registry = declaration_registry(module)
    (entry,) = module.entries
    (type_,) = (item.type for item in entry.parameters if item.name == "c")
    for at in range(ENCODED[spelled]):
        element = held_element(type_, element_at(type_, at, registry), registry, None)
        assert typed_host_value(registry, type_, at) == element
        assert encode_inputs(module, {"c": cast(HostValue, element)}) == {"c": at}
        assert encode_inputs(module, {"c": at}) == {"c": at}
    with pytest.raises(HostValueError):
        encode_inputs(module, {"c": ENCODED[spelled]})


def test_the_encoder_reaches_every_position_of_a_value() -> None:
    module = checked(PAIR)
    weights = torch.tensor(WEIGHTS)
    encoded = encode_inputs(module, {"c": ({"blue": []}, 1), "w": weights})
    assert encoded["c"] == (2, 1)
    assert encoded["w"] is weights
    assert encode_inputs(
        checked(ROWS), {"c": ({"blue": []}, {"red": []})}, program="p"
    ) == {"c": (2, 0)}


def test_the_encoder_names_what_it_cannot_encode() -> None:
    module = checked(PAIR)
    with pytest.raises(KeyError, match="no parameter d"):
        encode_inputs(module, {"d": 0})
    with pytest.raises(ValueError, match="does not declare a program named 'q'"):
        encode_inputs(module, {}, program="q")
