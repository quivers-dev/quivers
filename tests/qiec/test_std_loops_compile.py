"""Every loop and integrator of the standard library runs on the compiled plan.

The documented examples of ``std.ode``, ``std.sde``, ``std.statespace`` and
``std.resampling`` are each run as the score of a program: the example's
call, its function arguments bound first, then the sum of every entry of
its result. The program must compile to a
[`MonadicProgram`][quivers.continuous.programs.MonadicProgram] whose joint
is a [`JointPlan`][quivers.effects.joint_plan.JointPlan], never a
[`CheckedProgram`][quivers.effects.checked_program.CheckedProgram], and its
joint must equal the example's stated value on both machines. A second test
checks that the examples reach every definition of these modules that folds,
scans or integrates, so a new loop cannot enter the library unexamined.
"""

from __future__ import annotations

from collections.abc import Iterator
import ast
from pathlib import Path
import re

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.effects.joint_plan import JointPlan, compiled_joint

#: The standard library's sources.
_STD = Path(__file__).resolve().parents[2] / "src" / "quivers" / "stdlib" / "std"

#: The modules whose loops and integrators are checked.
_MODULES: tuple[str, ...] = ("ode", "sde", "statespace", "resampling")

#: A definition's header: name, static binders, parameters, result type.
_HEADER = re.compile(
    r"^(?:export )?define (\w+)(?:\[([^\]]*)\])?\((.*)\) : (.+) !\{\} =$"
)

#: A documented example: the call, the stated value, the tolerance.
_EXAMPLE = re.compile(r"^#!\s+expect (.+) == (.+) within (\S+)$")

#: A call whose arguments are all named.
_CALL = re.compile(r"^(\w+)\((.*)\)$", re.S)

#: The calls that loop or integrate.
_LOOPS = re.compile(r"\b(fold|scan|odeint|sdeint)\(")

#: The relative accuracy float64 is held to against an exact stated value.
_EPS = torch.finfo(torch.float64).eps


def _split(text: str) -> list[str]:
    """Split a comma-separated list at its top level.

    Parameters
    ----------
    text : str
        The list's text.

    Returns
    -------
    list[str]
        Each item, stripped.
    """
    items: list[str] = []
    depth = 0
    current = ""
    for char in text:
        depth += char in "([{"
        depth -= char in ")]}"
        if char == "," and depth == 0:
            items.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        items.append(current.strip())
    return items


class _Definition:
    """A definition's header and body, read from its source.

    Parameters
    ----------
    binders : list[str]
        The static binders, in order.
    parameters : list[str]
        The parameters, in order.
    result : str
        The result type.
    body : str
        The body's text.
    """

    def __init__(
        self, binders: list[str], parameters: list[str], result: str, body: str
    ) -> None:
        self.binders = binders
        self.parameters = parameters
        self.result = result
        self.body = body


def _definitions(text: str) -> dict[str, _Definition]:
    """Every definition of a module, by name.

    Parameters
    ----------
    text : str
        The module's source.

    Returns
    -------
    dict[str, _Definition]
        Each definition's header and body.
    """
    found: dict[str, _Definition] = {}
    lines = text.splitlines()
    for number, line in enumerate(lines):
        match = _HEADER.match(line)
        if match is None:
            continue
        name, binders, parameters, result = match.groups()
        body: list[str] = []
        for following in lines[number + 1 :]:
            if following and not following.startswith(" "):
                break
            body.append(following)
        found[name] = _Definition(
            [item.split(":")[0].strip() for item in _split(binders or "")],
            [item.split(":")[0].strip() for item in _split(parameters)],
            result.strip(),
            "\n".join(body),
        )
    return found


def _lowered(call: str, definitions: dict[str, _Definition], lets: list[str]) -> str:
    """A call with named arguments as positional binds, innermost first.

    Parameters
    ----------
    call : str
        The call, or a literal argument.
    definitions : dict[str, _Definition]
        The module's definitions.
    lets : list[str]
        The binds made so far; each call this one makes joins it.

    Returns
    -------
    str
        The literal itself, or the name the call's result is bound to.
    """
    match = _CALL.match(call.strip())
    if match is None or match.group(1) not in definitions:
        return call.strip()
    name, arguments = match.groups()
    named = {
        key.strip(): value.strip()
        for key, value in (item.split("=", 1) for item in _split(arguments))
    }
    definition = definitions[name]
    values = [
        _lowered(named[item], definitions, lets) for item in definition.parameters
    ]
    binders = (
        f"[{', '.join(named[item] for item in definition.binders)}]"
        if definition.binders
        else ""
    )
    lets.append(f"M.{name}{binders}({', '.join(values)})")
    return f"a{len(lets)}"


def _total(name: str, rank: int, level: int = 0) -> str:
    """The sum of every entry of a tensor.

    Parameters
    ----------
    name : str
        The tensor's expression.
    rank : int
        Its number of axes.
    level : int
        The nesting depth, for fresh binder names.

    Returns
    -------
    str
        The expression summing it.
    """
    if rank == 0:
        return name
    if rank == 1:
        return f"sum({name})"
    item = f"e{level}"
    return f"sum(map({name}, {item} -> {_total(item, rank - 1, level + 1)}))"


class _Case:
    """One documented example as a program.

    Parameters
    ----------
    module : str
        The module.
    call : str
        The example's call.
    expected : float
        The sum of every entry of the stated value.
    tolerance : float
        The stated tolerance.
    source : str
        The program.
    """

    def __init__(
        self, module: str, call: str, expected: float, tolerance: float, source: str
    ) -> None:
        self.module = module
        self.call = call
        self.expected = expected
        self.tolerance = tolerance
        self.source = source


def _flat_sum(text: str) -> float:
    """The sum of every number in a nested literal list.

    Parameters
    ----------
    text : str
        The literal.

    Returns
    -------
    float
        The sum, in float64.
    """
    return float(torch.tensor(ast.literal_eval(text), dtype=torch.float64).sum())


def _cases() -> Iterator[_Case]:
    """Every documented example of the checked modules.

    Yields
    ------
    _Case
        The example as a program.
    """
    for module in _MODULES:
        text = (_STD / f"{module}.qvr").read_text()
        definitions = _definitions(text)
        for line in text.splitlines():
            match = _EXAMPLE.match(line)
            if match is None:
                continue
            call, value, tolerance = match.groups()
            lets: list[str] = []
            _lowered(call, definitions, lets)
            subject = _CALL.match(call)
            assert subject is not None
            rank = definitions[subject.group(1)].result.count("Fin ")
            binds = "".join(
                f"    let a{number} <- {item}\n"
                for number, item in enumerate(lets, start=1)
            )
            source = f"""
import std.{module} as M

object One : FinSet 1

define probe() : Real !{{}} =
{binds}    return {_total(f"a{len(lets)}", rank)}

object Values : Real 1

program check : One -> Values
    let v <- probe()
    let w <- sample Normal(loc=0.0, scale=1.0)
    score s = v
    return w

export check
"""
            yield _Case(module, call, _flat_sum(value), float(tolerance), source)


#: A group's enumeration, which folds a shuffle and has no documented
#: example: the two within-block permutations of three units whose first two
#: share a block, weighed by position, sum to ``210 + 201``.
_GROUP = _Case(
    "resampling",
    "block_permutations(n=3, blocks=[0, 0, 1])",
    411.0,
    0.0,
    """
import std.resampling as M

object One : FinSet 1

define probe() : Real !{} =
    let g <- M.block_permutations[3]([0, 0, 1])
    let first <- g.element(0)
    let second <- g.element(1)
    let weights = [1.0, 10.0, 100.0]
    return sum(real(first) * weights) + sum(real(second) * weights)

object Values : Real 1

program check : One -> Values
    let v <- probe()
    let w <- sample Normal(loc=0.0, scale=1.0)
    score s = v
    return w

export check
""",
)

_CASES: tuple[_Case, ...] = (*_cases(), _GROUP)


@pytest.mark.parametrize(
    "case", _CASES, ids=[f"{case.module}:{case.call[:60]}" for case in _CASES]
)
def test_a_std_example_runs_on_the_compiled_plan_at_its_stated_value(
    case: _Case,
) -> None:
    program = loads(case.source).morphism
    assert isinstance(program, MonadicProgram)
    run = torch.zeros(1, 1)
    values = {"w": torch.zeros(1, dtype=torch.float64)}
    assert isinstance(compiled_joint(program, run, dict(values)), JointPlan)
    prior = float(
        torch.distributions.Normal(0.0, 1.0).log_prob(
            torch.tensor(0.0, dtype=torch.float64)
        )
    )
    compiled = float(program.log_joint(run, dict(values)).sum()) - prior
    reference = (
        float(REFERENCE_EVALUATOR.log_joint(program, run, dict(values)).sum()) - prior
    )
    # The stated tolerance is over the rationals; float64 rounds each step.
    tolerance = max(case.tolerance, 8 * _EPS * max(1.0, abs(case.expected)))
    assert compiled == pytest.approx(case.expected, rel=0.0, abs=tolerance)
    assert reference == pytest.approx(case.expected, rel=0.0, abs=tolerance)


def test_the_examples_reach_every_loop_of_the_checked_modules() -> None:
    for module in _MODULES:
        text = (_STD / f"{module}.qvr").read_text()
        definitions = _definitions(text)
        reached: set[str] = set()
        pending = [
            name
            for case in _CASES
            if case.module == module
            for name in re.findall(r"M\.(\w+)", case.source)
        ]
        while pending:
            name = pending.pop()
            if name in reached:
                continue
            reached.add(name)
            pending.extend(
                callee
                for callee in definitions
                if re.search(rf"\b{callee}\b", definitions[name].body)
            )
        looping = {
            name
            for name, definition in definitions.items()
            if _LOOPS.search(definition.body)
        }
        assert looping <= reached, (module, sorted(looping - reached))
