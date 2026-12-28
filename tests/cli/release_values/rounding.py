"""How far rounding alone moves the density that the reference machine gives.

The reference machine and the tensor program sum and factor in different
orders, so where a density is ill conditioned, as that of a Gaussian process at
two locations that nearly coincide, they can differ by more than the tolerance
although each is right to its last places. How many digits the reference
determines is measured on the reference alone, by Monte Carlo arithmetic: its
density is computed again with random roundings, and the greatest distance of
those results from the density is the part of it that rounding decides.

- What is perturbed: the result of every binary arithmetic operation, and of
  every call of a function of `math`, in the modules that give the reference
  machine its densities. The inputs, the draws and the parameters are the
  recorded ones, and nothing else of the machine is changed.
- By how much: a finite nonzero result is left as it is with probability one
  half, and moved to the next double above or below with one quarter each.
- How often: `ROUNDINGS` times, with the generator seeded at 0, 1 and so on, so
  the same run gives the same distance again.

The measure asks for no family and takes nothing from the tensor program.
"""

from __future__ import annotations

import ast
import inspect
import math
import platform
import random
import re
import subprocess
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

from quivers.qiec import distributions

ROUNDINGS = 16
"""The number of times a density is computed again."""

LEAST_DIGITS = 1e-9
"""The greatest relative distance that rounding may account for. A density
that rounding moves further is not determined to nine digits, which no
comparison can rely on."""

_PERTURBED = "__perturbed"
_SOURCE = random.Random(0)


def _perturbed[T](value: T) -> T | float:
    """A result as another rounding of it could have come out.

    Parameters
    ----------
    value : T
        The result of an operation.

    Returns
    -------
    T or float
        For a finite nonzero real number, itself or the number next to it on
        either side; any other value as it is.
    """
    if type(value) is not float or not math.isfinite(value) or value == 0.0:
        return value
    if _SOURCE.random() < 0.5:
        return value
    return math.nextafter(value, _SOURCE.choice((-math.inf, math.inf)))


class _Perturb(ast.NodeTransformer):
    """Passes the result of each operation in a function through `_perturbed`."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """Perturb an arithmetic operation.

        Parameters
        ----------
        node : ast.BinOp
            The operation.

        Returns
        -------
        ast.expr
            The call that perturbs its result.
        """
        self.generic_visit(node)
        return ast.Call(ast.Name(_PERTURBED, ast.Load()), [node], [])

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Perturb the result of a function of `math`.

        Parameters
        ----------
        node : ast.Call
            The call.

        Returns
        -------
        ast.expr
            The call that perturbs its result, or another call as it is.
        """
        self.generic_visit(node)
        function = node.func
        if (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "math"
        ):
            return ast.Call(ast.Name(_PERTURBED, ast.Load()), [node], [])
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        """Leave the annotation of an assignment as it is.

        Parameters
        ----------
        node : ast.AnnAssign
            The assignment.

        Returns
        -------
        ast.AnnAssign
            The assignment with its value rewritten.
        """
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        """Leave the annotation of a parameter as it is.

        Parameters
        ----------
        node : ast.arg
            The parameter.

        Returns
        -------
        ast.arg
            The parameter.
        """
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """Rewrite a function's body, and not its signature.

        Parameters
        ----------
        node : ast.FunctionDef
            The function.

        Returns
        -------
        ast.FunctionDef
            The function.
        """
        node.body = [self.visit(statement) for statement in node.body]
        return node


def _perturbed_module(module: ModuleType) -> ModuleType:
    """A copy of a module whose operations are perturbed.

    Parameters
    ----------
    module : ModuleType
        The module.

    Returns
    -------
    ModuleType
        The copy, which imports what `sys.modules` holds.
    """
    tree = ast.fix_missing_locations(
        _Perturb().visit(ast.parse(inspect.getsource(module)))
    )
    made = ModuleType(module.__name__)
    made.__dict__.update({_PERTURBED: _perturbed, "__file__": module.__file__})
    exec(compile(tree, str(module.__file__), "exec"), made.__dict__)
    return made


@cache
def _perturbed_densities() -> ModuleType:
    """The reference families with perturbed operations.

    Returns
    -------
    ModuleType
        The copy of the module of the reference backend, made over a copy of
        each module that it takes densities from.
    """
    package = distributions.__name__.rpartition(".")[0]
    sources = [
        name
        for name, module in sys.modules.items()
        if name.startswith(f"{package}.") and "DENSITIES" in vars(module)
    ]
    made: dict[str, ModuleType] = {}
    for name in (*sources, distributions.__name__):
        with patch.dict(sys.modules, made):
            made[name] = _perturbed_module(sys.modules[name])
    return made[distributions.__name__]


def rounding_spread(score: Callable[[], float], stated: float) -> float:
    """How far a reference density moves when its operations round otherwise.

    Parameters
    ----------
    score : Callable[[], float]
        Computes the density on the reference machine.
    stated : float
        The density as the machine gave it.

    Returns
    -------
    float
        The greatest distance from it of `ROUNDINGS` densities, each computed
        with its own random roundings.
    """
    densities = vars(_perturbed_densities())["_DENSITIES"]
    furthest = 0.0
    with patch.object(distributions, "_DENSITIES", densities):
        for seed in range(ROUNDINGS):
            _SOURCE.seed(seed)
            furthest = max(furthest, abs(score() - stated))
    return furthest


@cache
def machine_name() -> str:
    """The processor and the linear algebra library of this process.

    Returns
    -------
    str
        The processor's model and the library torch was built with. The last
        places of a density that rounding decides may differ between two of
        these.

    Raises
    ------
    ValueError
        If the system does not name them.
    """
    if platform.system() == "Darwin":
        asked = ["sysctl", "-n", "machdep.cpu.brand_string"]
        model = subprocess.run(
            asked, capture_output=True, text=True, check=True
        ).stdout.strip()
    else:
        named = re.search(
            r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M
        )
        if named is None:
            raise ValueError("/proc/cpuinfo names no processor model")
        model = named[1]
    library = re.search(r"\bBLAS_INFO=(\w+)", torch.__config__.show())
    if library is None:
        raise ValueError("torch names no linear algebra library")
    return f"{model}, {library[1]}"


def within_rounding(one: float, stated: float, spread: float) -> bool:
    """Whether rounding accounts for the distance of a density from another.

    Parameters
    ----------
    one : float
        The density another runtime gives.
    stated : float
        The density the reference machine gives.
    spread : float
        How far rounding moves the second.

    Returns
    -------
    bool
        Whether the first is no further from the second than rounding moves
        it, for a density that is determined to nine digits.
    """
    if not (math.isfinite(one) and math.isfinite(stated)):
        return False
    return abs(one - stated) <= spread and spread <= LEAST_DIGITS * max(
        1.0, abs(stated)
    )
