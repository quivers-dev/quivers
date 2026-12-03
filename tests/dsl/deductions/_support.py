"""Typed access to compiled deductions and reference-machine runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from quivers.dsl import Compiler, parse
from quivers.qiec import QiecModule
from quivers.qiec.program_runtime import run_deduction
from quivers.stochastic.agenda import DeductionSystem


def deduction_system(source: str, name: str = "CCG") -> DeductionSystem:
    """Compile a source and return one of its deductions.

    Parameters
    ----------
    source : str
        QVR text.
    name : str
        The deduction.

    Returns
    -------
    DeductionSystem
        The compiled agenda-driven system.
    """
    deductions = getattr(Compiler(parse(source)).compile(), "deductions")
    assert isinstance(deductions, dict)
    system = deductions[name]
    assert isinstance(system, DeductionSystem)
    return system


def families(system: DeductionSystem) -> nn.ParameterDict:
    """The shared weight families of a compiled deduction.

    Parameters
    ----------
    system : DeductionSystem
        The deduction.

    Returns
    -------
    nn.ParameterDict
        One parameter per family index the rules name.
    """
    found = system.modules["_rule_module"].get_submodule("families")
    assert isinstance(found, nn.ParameterDict)
    return found


def reference_weight(
    module: QiecModule,
    tokens: Sequence[str],
    parameters: Mapping[str, float] | None = None,
    name: str = "CCG",
) -> float:
    """The goal weight of a sentence on the reference machine.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    tokens : Sequence[str]
        The sentence.
    parameters : Mapping[str, float] | None
        Learned weights by name.
    name : str
        The deduction.

    Returns
    -------
    float
        The weight.
    """
    weight = run_deduction(module, name, tokens=tokens, parameters=parameters).weight
    assert isinstance(weight, torch.Tensor | float)
    return float(weight)
